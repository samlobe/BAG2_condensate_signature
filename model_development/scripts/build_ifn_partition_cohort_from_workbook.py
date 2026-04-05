#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import re
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Iterable

UNIPROT_PAT = re.compile(
    r"\b[A-NR-Z][0-9][A-Z0-9]{3}[0-9](?:-[0-9]+)?\b|\b[OPQ][0-9][A-Z0-9]{3}[0-9](?:-[0-9]+)?\b"
)
NS = {"main": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
REL_NS = {"rel": "http://schemas.openxmlformats.org/package/2006/relationships"}
WB_NS = {"rel": "http://schemas.openxmlformats.org/officeDocument/2006/relationships"}


def extract_ids(values: Iterable[str]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for value in values:
        for token in UNIPROT_PAT.findall(str(value)):
            acc = token.split("-")[0]
            if acc not in seen:
                out.append(acc)
                seen.add(acc)
    return out


def _shared_strings(zf: zipfile.ZipFile) -> list[str]:
    path = "xl/sharedStrings.xml"
    if path not in zf.namelist():
        return []
    root = ET.fromstring(zf.read(path))
    out: list[str] = []
    for si in root.findall("main:si", NS):
        texts = [t.text or "" for t in si.findall('.//main:t', NS)]
        out.append("".join(texts))
    return out


def _sheet_target(zf: zipfile.ZipFile, sheet_name: str | None) -> str:
    wb = ET.fromstring(zf.read("xl/workbook.xml"))
    rels = ET.fromstring(zf.read("xl/_rels/workbook.xml.rels"))
    rel_map = {
        rel.attrib["Id"]: rel.attrib["Target"]
        for rel in rels.findall("rel:Relationship", REL_NS)
    }
    sheets = wb.find("main:sheets", NS)
    if sheets is None:
        raise RuntimeError("Workbook has no sheets")
    chosen = None
    for sheet in sheets.findall("main:sheet", NS):
        if sheet_name is None or sheet.attrib.get("name") == sheet_name:
            chosen = sheet
            break
    if chosen is None:
        names = [sheet.attrib.get("name", "") for sheet in sheets.findall("main:sheet", NS)]
        raise RuntimeError(f"Could not find sheet {sheet_name!r}; available: {names}")
    rel_id = chosen.attrib.get(f"{{{WB_NS['rel']}}}id")
    if rel_id not in rel_map:
        raise RuntimeError(f"Missing relationship for sheet {chosen.attrib.get('name')}")
    target = rel_map[rel_id]
    if not target.startswith("xl/"):
        target = f"xl/{target}"
    return target


def read_workbook_columns(xlsx_path: Path, sheet_name: str | None = None) -> tuple[list[str], list[str], str]:
    with zipfile.ZipFile(xlsx_path) as zf:
        shared = _shared_strings(zf)
        sheet_path = _sheet_target(zf, sheet_name)
        root = ET.fromstring(zf.read(sheet_path))
        rows = root.findall("main:sheetData/main:row", NS)
        if not rows:
            raise RuntimeError("Selected sheet is empty")

        def cell_value(cell: ET.Element) -> str:
            cell_type = cell.attrib.get("t")
            if cell_type == "inlineStr":
                return "".join(t.text or "" for t in cell.findall('.//main:t', NS))
            v = cell.find("main:v", NS)
            if v is None or v.text is None:
                return ""
            text = v.text
            if cell_type == "s":
                return shared[int(text)]
            return text

        def row_map(row: ET.Element) -> dict[str, str]:
            out: dict[str, str] = {}
            for cell in row.findall("main:c", NS):
                ref = cell.attrib.get("r", "")
                col = ''.join(ch for ch in ref if ch.isalpha())
                out[col] = cell_value(cell).strip()
            return out

        header = row_map(rows[0])
        col_a = header.get("A", "")
        col_b = header.get("B", "")
        whole_vals: list[str] = []
        apex_vals: list[str] = []
        for row in rows[1:]:
            vals = row_map(row)
            if vals.get("A"):
                whole_vals.append(vals["A"])
            if vals.get("B"):
                apex_vals.append(vals["B"])
        return whole_vals, apex_vals, f"{col_a}|{col_b}"


def read_expression_rows(expr_tsv: Path) -> tuple[list[str], dict[str, dict[str, str]]]:
    with expr_tsv.open(newline="") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        fieldnames = reader.fieldnames or []
        mapping: dict[str, dict[str, str]] = {}
        for row in reader:
            pid = (row.get("protein_id") or "").strip()
            if pid:
                mapping[pid] = row
    return fieldnames, mapping


def main() -> None:
    p = argparse.ArgumentParser(description="Build the IFN partitioning cohort from Camila's workbook.")
    p.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    p.add_argument("--workbook", type=Path, required=True)
    p.add_argument("--sheet", type=str, default="Intersections")
    p.add_argument(
        "--expression-tsv",
        type=Path,
        default=Path("model_development/data/processed/protein_expression_features_proteomics.tsv"),
    )
    p.add_argument(
        "--labels-out",
        type=Path,
        default=Path("model_development/data/processed/protein_label_table_ifn_partition.tsv"),
    )
    p.add_argument(
        "--merged-out",
        type=Path,
        default=Path("model_development/data/processed/protein_label_expression_ifn_partition_merged.tsv"),
    )
    p.add_argument(
        "--summary-out",
        type=Path,
        default=Path("model_development/data/processed/ifn_partition_cohort_summary.tsv"),
    )
    args = p.parse_args()

    root = args.root
    workbook = args.workbook if args.workbook.is_absolute() else root / args.workbook
    expr_tsv = args.expression_tsv if args.expression_tsv.is_absolute() else root / args.expression_tsv
    labels_out = args.labels_out if args.labels_out.is_absolute() else root / args.labels_out
    merged_out = args.merged_out if args.merged_out.is_absolute() else root / args.merged_out
    summary_out = args.summary_out if args.summary_out.is_absolute() else root / args.summary_out

    whole_vals, apex_vals, sheet_cols = read_workbook_columns(workbook, args.sheet)
    whole_ids = set(extract_ids(whole_vals))
    apex_ids = set(extract_ids(apex_vals))
    pos_ids = set(apex_ids)
    neg_ids = set(whole_ids) - pos_ids
    cohort_ids = sorted(pos_ids | neg_ids)

    labels_out.parent.mkdir(parents=True, exist_ok=True)
    merged_out.parent.mkdir(parents=True, exist_ok=True)
    summary_out.parent.mkdir(parents=True, exist_ok=True)

    label_fields = [
        "protein_id",
        "label",
        "label_name",
        "label_source",
        "source_whole_cell_ifn",
        "source_apex_bag2_ifn",
    ]
    with labels_out.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=label_fields, delimiter="\t")
        writer.writeheader()
        for pid in cohort_ids:
            label = 1 if pid in pos_ids else 0
            writer.writerow(
                {
                    "protein_id": pid,
                    "label": label,
                    "label_name": "positive" if label == 1 else "negative",
                    "label_source": "Camila_IFN_whole_cell_vs_APEX2_BAG2_partitioning",
                    "source_whole_cell_ifn": 1 if pid in whole_ids else 0,
                    "source_apex_bag2_ifn": 1 if pid in apex_ids else 0,
                }
            )

    expr_fields, expr_rows = read_expression_rows(expr_tsv)
    merged_fields = label_fields + [f for f in expr_fields if f != "protein_id"]
    with merged_out.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=merged_fields, delimiter="\t")
        writer.writeheader()
        for pid in cohort_ids:
            label = 1 if pid in pos_ids else 0
            row = {
                "protein_id": pid,
                "label": label,
                "label_name": "positive" if label == 1 else "negative",
                "label_source": "Camila_IFN_whole_cell_vs_APEX2_BAG2_partitioning",
                "source_whole_cell_ifn": 1 if pid in whole_ids else 0,
                "source_apex_bag2_ifn": 1 if pid in apex_ids else 0,
            }
            row.update({k: v for k, v in expr_rows.get(pid, {}).items() if k != "protein_id"})
            writer.writerow(row)

    mapped_expr = sum(1 for pid in cohort_ids if pid in expr_rows)
    workbook_label = workbook.name
    with summary_out.open("w", newline="") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=["metric", "value"],
            delimiter="\t",
        )
        writer.writeheader()
        for metric, value in [
            ("workbook", workbook_label),
            ("sheet", args.sheet),
            ("sheet_columns", sheet_cols),
            ("n_whole_cell_ifn_unique", len(whole_ids)),
            ("n_apex_bag2_ifn_unique", len(apex_ids)),
            ("n_overlap_whole_and_apex", len(whole_ids & apex_ids)),
            ("n_whole_only_negatives", len(neg_ids)),
            ("n_apex_only_positives", len(apex_ids - whole_ids)),
            ("n_cohort_total", len(cohort_ids)),
            ("n_positive", len(pos_ids)),
            ("n_negative", len(neg_ids)),
            ("n_with_expression_features", mapped_expr),
        ]:
            writer.writerow({"metric": metric, "value": value})

    print(f"Wrote {labels_out}")
    print(f"Wrote {merged_out}")
    print(f"Wrote {summary_out}")
    print(
        f"Cohort: total={len(cohort_ids)} pos={len(pos_ids)} neg={len(neg_ids)} overlap={len(whole_ids & apex_ids)} expr_mapped={mapped_expr}"
    )


if __name__ == "__main__":
    main()
