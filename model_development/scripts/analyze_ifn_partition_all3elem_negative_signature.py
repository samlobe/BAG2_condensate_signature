#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
from scipy.stats import mannwhitneyu

from analyze_ifn_partition_motif_signatures import (
    ROOT,
    collect_cached_rows,
    collect_missing_rows,
    load_artifact,
)


NEG = set("DE")
POS = set("KRH")


def frac_group(seq: str, group: set[str]) -> float:
    s = str(seq)
    if not s:
        return float("nan")
    return sum(s.count(a) for a in group) / len(s)


def summarize_split(df: pd.DataFrame, feature: str, label: str) -> dict:
    q1 = df["predicted_probability"].quantile(0.25)
    q3 = df["predicted_probability"].quantile(0.75)
    low = df.loc[df["predicted_probability"] <= q1, feature].dropna().to_numpy()
    high = df.loc[df["predicted_probability"] >= q3, feature].dropna().to_numpy()
    p = mannwhitneyu(high, low, alternative="two-sided").pvalue
    return {
        "group": label,
        "feature": feature,
        "n_total": int(len(df)),
        "n_low": int(len(low)),
        "n_high": int(len(high)),
        "score_q25": float(q1),
        "score_q75": float(q3),
        "median_low": float(pd.Series(low).median()),
        "median_high": float(pd.Series(high).median()),
        "median_diff_high_minus_low": float(pd.Series(high).median() - pd.Series(low).median()),
        "p_value": float(p),
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Analyze omnibus acidic signature across all exposed 3-element motifs.")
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
        default=ROOT / "model_development" / "data" / "interim" / "ifn_partition_missing_all3elem_exposed_25_35_embeddings.tsv",
    )
    p.add_argument(
        "--out-prefix",
        type=Path,
        default=ROOT / "model_development" / "results" / "current_ifn_partition" / "tables" / "ifn_partition_all3elem_exposed_25_35",
    )
    args = p.parse_args()

    artifact_meta, artifact_arr = load_artifact(args.artifact)
    cohort = pd.read_csv(args.cohort_table, sep="\t", usecols=["protein_id"])
    proteins = sorted(cohort["protein_id"].unique())
    cached_proteins = [pid for pid in proteins if (args.cached_runs_dir / pid).exists()]

    cached_df = collect_cached_rows(cached_proteins, args.cached_runs_dir, artifact_meta, artifact_arr)
    missing_df = collect_missing_rows(args.missing_embeddings, args.missing_structure_dir, artifact_meta, artifact_arr)
    all_df = pd.concat([cached_df, missing_df], ignore_index=True)
    all_df = all_df.loc[(all_df["n_elements"] == 3) & (all_df["length_total"].between(25, 35)) & (all_df["fraction_exposed"] > 0.4)].copy()
    all_df["frac_negative_total"] = all_df["sequence"].map(lambda s: frac_group(s, NEG))
    all_df["frac_positive_total"] = all_df["sequence"].map(lambda s: frac_group(s, POS))
    all_df["net_charge_total"] = all_df["frac_negative_total"] - all_df["frac_positive_total"]
    all_df["net_charge_exposed"] = all_df["frac_negative_exposed"] - all_df["frac_positive_exposed"]

    out_base = Path(str(args.out_prefix))
    out_base.parent.mkdir(parents=True, exist_ok=True)
    all_df.to_csv(out_base.parent / f"{out_base.name}_scored.tsv", sep="\t", index=False)

    features = ["frac_negative_total", "frac_negative_exposed", "net_charge_total", "net_charge_exposed"]
    rows = []
    for feat in features:
        rows.append(summarize_split(all_df, feat, "ALL_3ELEM"))
    overall = pd.DataFrame(rows)
    overall.to_csv(out_base.parent / f"{out_base.name}_overall_stats.tsv", sep="\t", index=False)

    by_pattern_rows = []
    for pattern, sub in all_df.groupby("pattern"):
        if len(sub) < 40:
            continue
        for feat in features:
            by_pattern_rows.append(summarize_split(sub, feat, pattern))
    by_pattern = pd.DataFrame(by_pattern_rows).sort_values(["feature", "p_value", "group"])
    by_pattern.to_csv(out_base.parent / f"{out_base.name}_by_pattern_stats.tsv", sep="\t", index=False)

    summary = {
        "n_total": int(len(all_df)),
        "n_proteins": int(all_df["protein_id"].nunique()),
        "pattern_counts": {k: int(v) for k, v in all_df["pattern"].value_counts().to_dict().items()},
    }
    (out_base.parent / f"{out_base.name}_summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
