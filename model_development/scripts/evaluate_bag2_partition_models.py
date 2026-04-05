#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler


# scikit-learn 1.7 emits deprecation warnings for the LogisticRegression penalty API.
# These scripts intentionally keep the fitted model behavior unchanged for release reproducibility.
warnings.filterwarnings(
    "ignore",
    message=r".*'penalty' was deprecated in version 1\.8.*",
    category=FutureWarning,
)
warnings.filterwarnings(
    "ignore",
    message=r".*Inconsistent values: penalty=.*",
    category=UserWarning,
)


C1_GRID = [0.01, 0.1, 0.5]
C2_GRID = [0.01, 0.1, 1.0]
EXPR_C_GRID = [0.01, 0.1, 1.0, 10.0]
MODEL_RANDOM_STATE = 123


def select_nonzero_l1(x_tr: np.ndarray, y_tr: np.ndarray, c1: float) -> np.ndarray:
    model = LogisticRegression(
        penalty="l1",
        C=c1,
        solver="liblinear",
        max_iter=10000,
        class_weight="balanced",
        random_state=MODEL_RANDOM_STATE,
    )
    model.fit(x_tr, y_tr)
    return np.where(model.coef_[0] != 0)[0]


def tune_expr(x_train: np.ndarray, y_train: np.ndarray, c_grid: Sequence[float]) -> tuple[float, Dict[str, float]]:
    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=123)
    best_c = None
    best_roc = -np.inf
    for c in c_grid:
        rocs: List[float] = []
        prs: List[float] = []
        for tri, vai in skf.split(x_train, y_train):
            scaler = StandardScaler()
            xtr = scaler.fit_transform(x_train[tri])
            xva = scaler.transform(x_train[vai])
            clf = LogisticRegression(
                C=c,
                solver="lbfgs",
                max_iter=10000,
                class_weight="balanced",
                random_state=MODEL_RANDOM_STATE,
            )
            clf.fit(xtr, y_train[tri])
            p = clf.predict_proba(xva)[:, 1]
            rocs.append(roc_auc_score(y_train[vai], p))
            prs.append(average_precision_score(y_train[vai], p))
        mean_roc = float(np.mean(rocs))
        if mean_roc > best_roc:
            best_roc = mean_roc
            best_c = float(c)
            best_info = {"cv_roc_auc_mean": mean_roc, "cv_pr_auc_mean": float(np.mean(prs))}
    if best_c is None:
        raise RuntimeError("Failed to tune expression baseline")
    return best_c, best_info


def tune_l1_l2(x_train: np.ndarray, y_train: np.ndarray) -> tuple[tuple[float, float], Dict[str, float]]:
    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=123)
    best_pair = None
    best_key = (-np.inf, -np.inf)
    best_info: Dict[str, float] = {}
    for c1 in C1_GRID:
        for c2 in C2_GRID:
            prs: List[float] = []
            rocs: List[float] = []
            nz_sizes: List[int] = []
            for tri, vai in skf.split(x_train, y_train):
                scaler = StandardScaler()
                xtr = scaler.fit_transform(x_train[tri])
                xva = scaler.transform(x_train[vai])
                nz = select_nonzero_l1(xtr, y_train[tri], c1)
                if len(nz) == 0:
                    continue
                nz_sizes.append(len(nz))
                clf = LogisticRegression(
                    C=c2,
                    solver="lbfgs",
                    max_iter=10000,
                    class_weight="balanced",
                    random_state=MODEL_RANDOM_STATE,
                )
                clf.fit(xtr[:, nz], y_train[tri])
                p = clf.predict_proba(xva[:, nz])[:, 1]
                prs.append(average_precision_score(y_train[vai], p))
                rocs.append(roc_auc_score(y_train[vai], p))
            if not prs:
                continue
            key = (float(np.mean(prs)), float(np.mean(rocs)))
            if key > best_key:
                best_key = key
                best_pair = (float(c1), float(c2))
                best_info = {
                    "cv_roc_auc_mean": float(np.mean(rocs)),
                    "cv_pr_auc_mean": float(np.mean(prs)),
                    "cv_mean_n_selected_features": float(np.mean(nz_sizes)),
                }
    if best_pair is None:
        raise RuntimeError("Failed to tune L1/L2 model")
    return best_pair, best_info


def evaluate_expr(df: pd.DataFrame, features: list[str], seeds: list[int], test_size: float) -> pd.DataFrame:
    d = df[["protein_id", "label"] + features].dropna().copy()
    X = d[features].to_numpy(dtype=np.float32)
    y = d["label"].to_numpy(dtype=int)
    rows = []
    for seed in seeds:
        sss = StratifiedShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
        tri, tei = next(sss.split(X, y))
        xtr, xte = X[tri], X[tei]
        ytr, yte = y[tri], y[tei]
        best_c, cv = tune_expr(xtr, ytr, EXPR_C_GRID)
        scaler = StandardScaler()
        xtr = scaler.fit_transform(xtr)
        xte = scaler.transform(xte)
        clf = LogisticRegression(
            C=best_c,
            solver="lbfgs",
            max_iter=10000,
            class_weight="balanced",
            random_state=MODEL_RANDOM_STATE,
        )
        clf.fit(xtr, ytr)
        p = clf.predict_proba(xte)[:, 1]
        rows.append({
            "seed": int(seed),
            "best_c": float(best_c),
            "test_roc_auc": float(roc_auc_score(yte, p)),
            "test_pr_auc": float(average_precision_score(yte, p)),
            "n_rows": int(len(d)),
            "n_train": int(len(ytr)),
            "n_test": int(len(yte)),
            "n_pos": int((d['label'] == 1).sum()),
            "n_neg": int((d['label'] == 0).sum()),
            **cv,
        })
    return pd.DataFrame(rows)


def evaluate_emb(df: pd.DataFrame, seeds: list[int], test_size: float) -> pd.DataFrame:
    feat_cols = [c for c in df.columns if c.startswith("emb_")]
    d = df[["protein_id", "label"] + feat_cols].dropna().copy()
    X = d[feat_cols].to_numpy(dtype=np.float32)
    y = d["label"].to_numpy(dtype=int)
    rows = []
    for seed in seeds:
        sss = StratifiedShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
        tri, tei = next(sss.split(X, y))
        xtr, xte = X[tri], X[tei]
        ytr, yte = y[tri], y[tei]
        (best_c1, best_c2), cv = tune_l1_l2(xtr, ytr)
        scaler = StandardScaler()
        xtr = scaler.fit_transform(xtr)
        xte = scaler.transform(xte)
        nz = select_nonzero_l1(xtr, ytr, best_c1)
        clf = LogisticRegression(
            C=best_c2,
            solver="lbfgs",
            max_iter=10000,
            class_weight="balanced",
            random_state=MODEL_RANDOM_STATE,
        )
        clf.fit(xtr[:, nz], ytr)
        p = clf.predict_proba(xte[:, nz])[:, 1]
        rows.append({
            "seed": int(seed),
            "best_c1": float(best_c1),
            "best_c2": float(best_c2),
            "test_roc_auc": float(roc_auc_score(yte, p)),
            "test_pr_auc": float(average_precision_score(yte, p)),
            "n_rows": int(len(d)),
            "n_train": int(len(ytr)),
            "n_test": int(len(yte)),
            "n_pos": int((d['label'] == 1).sum()),
            "n_neg": int((d['label'] == 0).sum()),
            "n_selected_features": int(len(nz)),
            **cv,
        })
    return pd.DataFrame(rows)


def summarize(metrics: pd.DataFrame, metric: str) -> dict[str, float]:
    arr = metrics[metric].to_numpy(dtype=float)
    return {
        f"{metric}_median": float(np.median(arr)),
        f"{metric}_p16": float(np.percentile(arr, 16)),
        f"{metric}_p84": float(np.percentile(arr, 84)),
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate expression, seq-only, and seq+struct BAG2 models on the IFN partition cohort.")
    p.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    p.add_argument("--expr-tsv", type=Path, required=True)
    p.add_argument("--seq-tsv", type=Path, required=True)
    p.add_argument("--seqstruct-tsv", type=Path, required=True)
    p.add_argument("--out-prefix", type=str, required=True)
    p.add_argument("--seeds", nargs="+", type=int, default=list(range(20)))
    p.add_argument("--test-size", type=float, default=0.30)
    args = p.parse_args()

    root = args.root
    out_dir = root / "model_development/results"
    out_dir.mkdir(parents=True, exist_ok=True)

    expr_path = args.expr_tsv if args.expr_tsv.is_absolute() else root / args.expr_tsv
    seq_path = args.seq_tsv if args.seq_tsv.is_absolute() else root / args.seq_tsv
    seqstruct_path = args.seqstruct_tsv if args.seqstruct_tsv.is_absolute() else root / args.seqstruct_tsv

    expr_df = pd.read_csv(expr_path, sep="\t")
    seq_df = pd.read_csv(seq_path, sep="\t")
    seqstruct_df = pd.read_csv(seqstruct_path, sep="\t")

    expr_metrics = evaluate_expr(expr_df, ["log2fc_I_vs_U", "log10_U"], args.seeds, args.test_size)
    seq_metrics = evaluate_emb(seq_df, args.seeds, args.test_size)
    seqstruct_metrics = evaluate_emb(seqstruct_df, args.seeds, args.test_size)

    all_metrics = []
    for model_name, df in [("expr_only", expr_metrics), ("esm3_seq_only", seq_metrics), ("esm3_seqstruct", seqstruct_metrics)]:
        g = df.copy()
        g.insert(0, "model", model_name)
        all_metrics.append(g)
    metrics = pd.concat(all_metrics, ignore_index=True)
    prefix_path = out_dir / args.out_prefix
    prefix_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path = prefix_path.parent / f"{prefix_path.name}_split_metrics.tsv"
    metrics.to_csv(metrics_path, sep="\t", index=False)

    summary_rows = []
    for model_name, g in metrics.groupby("model"):
        row = {
            "model": model_name,
            "n_splits": int(len(g)),
            "n_rows": int(g["n_rows"].iloc[0]),
            "n_pos": int(g["n_pos"].iloc[0]),
            "n_neg": int(g["n_neg"].iloc[0]),
        }
        row.update(summarize(g, "test_roc_auc"))
        row.update(summarize(g, "test_pr_auc"))
        if "n_selected_features" in g.columns:
            row["mean_n_selected_features"] = float(g["n_selected_features"].mean())
        summary_rows.append(row)
    summary_df = pd.DataFrame(summary_rows).sort_values("test_roc_auc_median", ascending=False)
    summary_path = prefix_path.parent / f"{prefix_path.name}_summary.tsv"
    summary_df.to_csv(summary_path, sep="\t", index=False)
    json_path = prefix_path.parent / f"{prefix_path.name}_summary.json"
    json_path.write_text(json.dumps(summary_rows, indent=2))
    print(summary_df.to_string(index=False))
    print(f"Wrote {metrics_path}")
    print(f"Wrote {summary_path}")
    print(f"Wrote {json_path}")


if __name__ == "__main__":
    main()
