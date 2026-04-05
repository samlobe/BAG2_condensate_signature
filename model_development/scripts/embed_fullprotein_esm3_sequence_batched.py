#!/usr/bin/env python3
from __future__ import annotations

import argparse
import gc
import json
import math
import time
from pathlib import Path

import pandas as pd
import torch
from esm.pretrained import ESM3_sm_open_v0
from esm.tokenization import get_esm3_model_tokenizers


def read_fasta_accession_map(path: Path) -> dict[str, str]:
    seqs: dict[str, str] = {}
    header = None
    parts: list[str] = []
    with path.open() as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if header is not None:
                    acc = header[1:].split("|")[0] if "|" in header else header[1:].split()[0]
                    seqs[acc] = "".join(parts)
                header = line
                parts = []
            else:
                parts.append(line)
    if header is not None:
        acc = header[1:].split("|")[0] if "|" in header else header[1:].split()[0]
        seqs[acc] = "".join(parts)
    return seqs


def flush_cuda() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()


def mean_pool_valid(embeddings: torch.Tensor, valid_token_count: int) -> torch.Tensor:
    return embeddings[1 : valid_token_count - 1, :].mean(dim=0)


def load_model(device: str):
    model = ESM3_sm_open_v0(device=device)
    model.eval()
    return model


def suggested_batch_size(length: int) -> int:
    if length <= 128:
        return 16
    if length <= 256:
        return 8
    if length <= 512:
        return 4
    if length <= 1024:
        return 2
    return 1


def make_batches(df: pd.DataFrame, max_batch_tokens: int) -> list[pd.DataFrame]:
    df = df.sort_values(["sequence_length", "protein_id"]).reset_index(drop=True)
    batches: list[pd.DataFrame] = []
    start = 0
    while start < len(df):
        current = [df.iloc[start]]
        max_len = int(df.iloc[start]["sequence_length"]) + 2
        target_batch = suggested_batch_size(int(df.iloc[start]["sequence_length"]))
        stop = start + 1
        while stop < len(df) and len(current) < target_batch:
            candidate = df.iloc[stop]
            cand_max_len = max(max_len, int(candidate["sequence_length"]) + 2)
            cand_batch_size = len(current) + 1
            if cand_max_len * cand_batch_size > max_batch_tokens:
                break
            if suggested_batch_size(int(candidate["sequence_length"])) < target_batch:
                break
            current.append(candidate)
            max_len = cand_max_len
            stop += 1
        batches.append(pd.DataFrame(current))
        start = stop
    return batches


def embed_batch_direct(batch_df: pd.DataFrame, seqs: dict[str, str], model, tokenizers, device: str) -> tuple[list[dict], list[dict]]:
    pad_id = tokenizers.sequence.pad_token_id
    pids = batch_df["protein_id"].astype(str).tolist()
    labels = batch_df["label"].astype(int).tolist()
    sequences = [seqs[pid] for pid in pids]
    token_lists = [tokenizers.sequence.encode(seq) for seq in sequences]
    max_len = max(len(toks) for toks in token_lists)
    x = torch.full((len(token_lists), max_len), pad_id, dtype=torch.int64, device=device)
    sequence_id = torch.zeros((len(token_lists), max_len), dtype=torch.int64, device=device)
    valid_lengths: list[int] = []

    for row_idx, toks in enumerate(token_lists):
        toks_tensor = torch.tensor(toks, dtype=torch.int64, device=device)
        x[row_idx, : len(toks)] = toks_tensor
        sequence_id[row_idx, : len(toks)] = 1
        valid_lengths.append(len(toks))

    batch_start = time.perf_counter()
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    with torch.no_grad():
        out = model.forward(sequence_tokens=x, sequence_id=sequence_id)
        batch_elapsed = time.perf_counter() - batch_start
        peak_gb = torch.cuda.max_memory_allocated() / 1e9 if device == "cuda" else 0.0
        records: list[dict] = []
        timings: list[dict] = []
        for row_idx, (pid, label, seq, valid_len) in enumerate(zip(pids, labels, sequences, valid_lengths)):
            pooled = mean_pool_valid(out.embeddings[row_idx], valid_len).detach().float().cpu()
            rec = {
                "protein_id": pid,
                "label": int(label),
                "sequence_length": int(len(seq)),
                "embedding_device": device,
                "embedding_method": "esm3_direct_forward",
                "batch_size_used": int(len(pids)),
            }
            for i, value in enumerate(pooled.tolist()):
                rec[f"emb_{i}"] = float(value)
            records.append(rec)
            timings.append(
                {
                    "protein_id": pid,
                    "sequence_length": int(len(seq)),
                    "embedding_device": device,
                    "batch_size_used": int(len(pids)),
                    "batch_elapsed_sec": float(batch_elapsed),
                    "amortized_sec_per_protein": float(batch_elapsed / len(pids)),
                    "batch_peak_gpu_gb": float(peak_gb),
                }
            )

    del x, sequence_id, out
    gc.collect()
    if device == "cuda":
        flush_cuda()
    return records, timings


def main() -> None:
    p = argparse.ArgumentParser(description="Efficient ESM3 sequence-only embedding for the IFN partition cohort.")
    p.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    p.add_argument("--labels", type=Path, default=Path("model_development/data/processed/protein_label_expression_ifn_partition_merged.tsv"))
    p.add_argument("--fasta", type=Path, default=Path("model_development/data/raw/uniprot_canonical_sequences.fasta"))
    p.add_argument("--out-csv", type=Path, default=Path("model_development/data/processed/ifn_partition_fullprotein_esm3_sequence_batched_le1800.tsv"))
    p.add_argument("--out-meta", type=Path, default=Path("model_development/data/processed/ifn_partition_fullprotein_esm3_sequence_batched_le1800_meta.json"))
    p.add_argument("--out-timings", type=Path, default=Path("model_development/data/processed/ifn_partition_fullprotein_esm3_sequence_batched_le1800_timings.tsv"))
    p.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    p.add_argument("--min-length", type=int, default=None)
    p.add_argument("--max-length", type=int, default=None)
    p.add_argument("--protein-ids", nargs="*", default=None)
    p.add_argument("--save-every-batches", type=int, default=10)
    p.add_argument("--max-batch-tokens", type=int, default=4096)
    args = p.parse_args()

    root = args.root
    labels_path = args.labels if args.labels.is_absolute() else root / args.labels
    fasta_path = args.fasta if args.fasta.is_absolute() else root / args.fasta
    out_csv = args.out_csv if args.out_csv.is_absolute() else root / args.out_csv
    out_meta = args.out_meta if args.out_meta.is_absolute() else root / args.out_meta
    out_timings = args.out_timings if args.out_timings.is_absolute() else root / args.out_timings
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    labels = pd.read_csv(labels_path, sep="\t")
    labels["protein_id"] = labels["protein_id"].astype(str)
    seqs = read_fasta_accession_map(fasta_path)
    labels["sequence_present_in_fasta"] = labels["protein_id"].isin(seqs)
    missing_seq_ids = sorted(labels.loc[~labels["sequence_present_in_fasta"], "protein_id"].astype(str).unique().tolist())
    if missing_seq_ids:
        print(
            f"Skipping {len(missing_seq_ids)} proteins missing from FASTA: "
            + ", ".join(missing_seq_ids[:10])
            + (" ..." if len(missing_seq_ids) > 10 else ""),
            flush=True,
        )
        labels = labels.loc[labels["sequence_present_in_fasta"]].copy()

    if args.protein_ids:
        keep = {str(pid) for pid in args.protein_ids}
        labels = labels.loc[labels["protein_id"].isin(keep)].copy()
    labels["sequence_length"] = labels["protein_id"].map(lambda pid: len(seqs[str(pid)]))
    if args.min_length is not None:
        labels = labels.loc[labels["sequence_length"] >= args.min_length].copy()
    if args.max_length is not None:
        labels = labels.loc[labels["sequence_length"] <= args.max_length].copy()
    if labels.empty:
        raise RuntimeError("No proteins remain after filters.")

    completed_ids: set[str] = set()
    records: list[dict] = []
    timings: list[dict] = []
    if out_csv.exists():
        prev = pd.read_csv(out_csv, sep="\t")
        if not prev.empty:
            prev["protein_id"] = prev["protein_id"].astype(str)
            completed_ids = set(prev["protein_id"])
            records = prev.to_dict(orient="records")
            print(f"Resuming embeddings from {out_csv}: {len(completed_ids)} proteins already done.", flush=True)
    if out_timings.exists():
        prev_t = pd.read_csv(out_timings, sep="\t")
        if not prev_t.empty:
            timings = prev_t.to_dict(orient="records")

    labels = labels.loc[~labels["protein_id"].isin(completed_ids)].copy()
    if labels.empty:
        print("All selected proteins already embedded.", flush=True)
        df = pd.DataFrame(records)
        df.to_csv(out_csv, sep="\t", index=False)
        pd.DataFrame(timings).to_csv(out_timings, sep="\t", index=False)
        return

    device = "cuda" if (args.device in {"auto", "cuda"} and torch.cuda.is_available()) else "cpu"
    tokenizers = get_esm3_model_tokenizers()
    model = load_model(device)
    batches = make_batches(labels, max_batch_tokens=args.max_batch_tokens)
    total_batches = len(batches)
    total_proteins = len(labels)
    done_proteins = 0
    overall_start = time.perf_counter()

    for batch_idx, batch_df in enumerate(batches, start=1):
        batch_records, batch_timings = embed_batch_direct(batch_df, seqs, model, tokenizers, device)
        records.extend(batch_records)
        timings.extend(batch_timings)
        done_proteins += len(batch_df)
        batch_max_len = int(batch_df["sequence_length"].max())
        print(
            f"[batch {batch_idx}/{total_batches}] embedded {done_proteins}/{total_proteins} proteins "
            f"(batch_size={len(batch_df)}, max_len={batch_max_len})",
            flush=True,
        )
        if batch_idx % args.save_every_batches == 0 or batch_idx == total_batches:
            pd.DataFrame(records).to_csv(out_csv, sep="\t", index=False)
            pd.DataFrame(timings).to_csv(out_timings, sep="\t", index=False)
            print(f"Checkpointed outputs -> {out_csv} and {out_timings}", flush=True)

    total_elapsed = time.perf_counter() - overall_start
    df = pd.DataFrame(records)
    df.to_csv(out_csv, sep="\t", index=False)
    timings_df = pd.DataFrame(timings)
    timings_df.to_csv(out_timings, sep="\t", index=False)

    meta = {
        "n_proteins": int(len(df)),
        "n_pos": int((df["label"] == 1).sum()),
        "n_neg": int((df["label"] == 0).sum()),
        "embedding_dim": int(sum(col.startswith("emb_") for col in df.columns)),
        "device": device,
        "model": "ESM3_sm_open_v0",
        "mode": "sequence_only",
        "embedding_method": "esm3_direct_forward",
        "labels_path": str(labels_path),
        "fasta_path": str(fasta_path),
        "min_length": args.min_length,
        "max_length": args.max_length,
        "protein_ids": args.protein_ids,
        "max_batch_tokens": int(args.max_batch_tokens),
        "total_batches": int(total_batches),
        "total_elapsed_sec": float(total_elapsed),
        "mean_amortized_sec_per_protein": float(timings_df["amortized_sec_per_protein"].mean()),
    }
    with out_meta.open("w") as handle:
        json.dump(meta, handle, indent=2)
    print(f"Wrote {out_csv}")
    print(f"Wrote {out_timings}")
    print(f"Wrote {out_meta}")


if __name__ == "__main__":
    main()
