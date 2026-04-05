#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import time
import urllib.error
import urllib.request
from pathlib import Path

UNIPROT_FASTA = "https://rest.uniprot.org/uniprotkb/{uniprot_id}.fasta"


def fetch_fasta_record(uniprot_id: str, timeout: float = 60.0) -> str:
    req = urllib.request.Request(
        UNIPROT_FASTA.format(uniprot_id=uniprot_id),
        headers={"User-Agent": "BAG2-condensate-signature/1.0"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8").strip()


def fasta_sequence_length(record: str) -> int:
    lines = [line.strip() for line in record.splitlines() if line.strip()]
    if not lines or not lines[0].startswith(">"):
        raise ValueError("Malformed FASTA record")
    return len("".join(lines[1:]))


def read_label_rows(labels_path: Path, id_col: str) -> list[dict[str, str]]:
    with labels_path.open(newline="") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        rows = list(reader)
    if not rows:
        return []
    if id_col not in rows[0]:
        raise KeyError(f"Column {id_col!r} not found in {labels_path}")
    return rows


def write_status(rows: list[dict[str, object]], status_out: Path) -> None:
    fieldnames = ["protein_id", "fetched", "sequence_length", "error"]
    with status_out.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    p = argparse.ArgumentParser(description="Download UniProt FASTA records for the proteins in a label table.")
    p.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    p.add_argument("--labels", type=Path, required=True)
    p.add_argument("--id-col", type=str, default="protein_id")
    p.add_argument("--out-fasta", type=Path, required=True)
    p.add_argument("--status-out", type=Path, required=True)
    p.add_argument("--sleep-seconds", type=float, default=0.1)
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    root = args.root
    labels_path = args.labels if args.labels.is_absolute() else root / args.labels
    out_fasta = args.out_fasta if args.out_fasta.is_absolute() else root / args.out_fasta
    status_out = args.status_out if args.status_out.is_absolute() else root / args.status_out

    labels = read_label_rows(labels_path, args.id_col)

    protein_ids = []
    seen = set()
    for row in labels:
        pid = str(row[args.id_col]).strip()
        if not pid or pid in seen:
            continue
        seen.add(pid)
        protein_ids.append(pid)

    out_fasta.parent.mkdir(parents=True, exist_ok=True)
    status_out.parent.mkdir(parents=True, exist_ok=True)
    if out_fasta.exists() and not args.overwrite:
        raise FileExistsError(f"{out_fasta} already exists; pass --overwrite to replace it")

    records: list[str] = []
    rows: list[dict[str, object]] = []
    for idx, pid in enumerate(protein_ids, start=1):
        row = {
            "protein_id": pid,
            "fetched": 0,
            "sequence_length": 0,
            "error": "",
        }
        try:
            record = fetch_fasta_record(pid)
            row["fetched"] = 1
            row["sequence_length"] = fasta_sequence_length(record)
            records.append(record)
        except (urllib.error.HTTPError, urllib.error.URLError, OSError, ValueError) as exc:
            row["error"] = str(exc)
        rows.append(row)
        if idx % 50 == 0:
            write_status(rows, status_out)
            print(f"[{idx}/{len(protein_ids)}] checkpointed {status_out}", flush=True)
        time.sleep(max(0.0, args.sleep_seconds))

    out_fasta.write_text("\n".join(records) + ("\n" if records else ""))
    write_status(rows, status_out)
    print(f"Wrote {out_fasta}")
    print(f"Wrote {status_out}")
    print(f"fetched\t{sum(int(r['fetched']) for r in rows)}")


if __name__ == "__main__":
    main()
