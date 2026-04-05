#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import time
import urllib.error
import urllib.request
from pathlib import Path

AFDB_API = "https://alphafold.ebi.ac.uk/api/prediction/{uniprot_id}"


def http_get_json(url: str) -> object:
    req = urllib.request.Request(url, headers={"User-Agent": "BAG2-condensate-signature/1.0"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.loads(resp.read().decode("utf-8"))


def http_download(url: str, out_path: Path) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": "BAG2-condensate-signature/1.0"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        out_path.write_bytes(resp.read())


def fetch_afdb_record(uniprot_id: str) -> dict[str, object]:
    payload = http_get_json(AFDB_API.format(uniprot_id=uniprot_id))
    if not isinstance(payload, list) or len(payload) == 0:
        raise RuntimeError(f"AlphaFoldDB API returned no entries for {uniprot_id}")
    return payload[0]


def read_label_rows(labels_path: Path, id_col: str = "protein_id") -> list[dict[str, str]]:
    with labels_path.open(newline="") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        rows = list(reader)
    if not rows:
        return []
    if id_col not in rows[0]:
        raise KeyError(f"Column {id_col!r} not found in {labels_path}")
    return rows


def write_status(rows: list[dict[str, object]], path: Path) -> None:
    fieldnames = ["protein_id", "copied_from_source", "downloaded_from_afdb", "file_exists", "error"]
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    p = argparse.ArgumentParser(description="Download AFDB models for a label table.")
    p.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    p.add_argument("--labels", type=Path, required=True)
    p.add_argument("--sequence-length-col", type=str, default="sequence_length")
    p.add_argument("--length-cutoff", type=int, default=1800)
    p.add_argument("--source-pdb-dir", type=Path, default=None)
    p.add_argument("--download-dir", type=Path, required=True)
    p.add_argument("--status-out", type=Path, required=True)
    p.add_argument("--sleep-seconds", type=float, default=0.1)
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    root = args.root
    labels_path = args.labels if args.labels.is_absolute() else root / args.labels
    source_pdb_dir = None
    if args.source_pdb_dir is not None:
        source_pdb_dir = args.source_pdb_dir if args.source_pdb_dir.is_absolute() else root / args.source_pdb_dir
    download_dir = args.download_dir if args.download_dir.is_absolute() else root / args.download_dir
    status_out = args.status_out if args.status_out.is_absolute() else root / args.status_out

    labels = read_label_rows(labels_path)
    if labels and args.sequence_length_col in labels[0]:
        filtered = []
        for row in labels:
            raw = (row.get(args.sequence_length_col) or "").strip()
            if not raw:
                continue
            try:
                if float(raw) <= float(args.length_cutoff):
                    filtered.append(row)
            except ValueError:
                continue
        labels = filtered
    download_dir.mkdir(parents=True, exist_ok=True)
    status_out.parent.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, object]] = []
    for idx, row in enumerate(labels, start=1):
        pid = str(row["protein_id"]).strip()
        target = download_dir / f"AF-{pid}-F1-model.pdb"
        source = source_pdb_dir / f"AF-{pid}-F1-model.pdb" if source_pdb_dir is not None else None
        status = {
            "protein_id": pid,
            "copied_from_source": 0,
            "downloaded_from_afdb": 0,
            "file_exists": 0,
            "error": "",
        }
        try:
            if source is not None and source.exists() and not args.overwrite:
                target.write_bytes(source.read_bytes())
                status["copied_from_source"] = 1
            elif target.exists() and not args.overwrite:
                pass
            else:
                rec = fetch_afdb_record(pid)
                pdb_url = str(rec.get("pdbUrl", ""))
                if not pdb_url:
                    raise RuntimeError(f"No pdbUrl returned for {pid}")
                http_download(pdb_url, target)
                status["downloaded_from_afdb"] = 1
            status["file_exists"] = int(target.exists() and target.stat().st_size > 0)
        except (urllib.error.HTTPError, urllib.error.URLError, OSError, RuntimeError, ValueError) as exc:
            status["error"] = str(exc)
        rows.append(status)
        if idx % 25 == 0:
            write_status(rows, status_out)
            print(f"[{idx}/{len(labels)}] checkpointed {status_out}", flush=True)
        time.sleep(max(0.0, args.sleep_seconds))

    write_status(rows, status_out)
    print(f"Wrote {status_out}")
    copied = sum(int(r["copied_from_source"]) for r in rows)
    downloaded = sum(int(r["downloaded_from_afdb"]) for r in rows)
    present = sum(int(r["file_exists"]) for r in rows)
    print(f"copied_from_source\t{copied}")
    print(f"downloaded_from_afdb\t{downloaded}")
    print(f"file_exists\t{present}")


if __name__ == "__main__":
    main()
