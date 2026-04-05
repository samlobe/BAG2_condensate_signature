#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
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


def tune_l1_l2(x_train: np.ndarray, y_train: np.ndarray, cv_folds: int = 3) -> tuple[tuple[float, float], Dict[str, float]]:
    skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=123)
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
                    "cv_pr_auc_mean": float(np.mean(prs)),
                    "cv_roc_auc_mean": float(np.mean(rocs)),
                    "cv_mean_n_selected_features": float(np.mean(nz_sizes)),
                }
    if best_pair is None:
        raise RuntimeError("No valid L1/L2 pair found")
    return best_pair, best_info


def main() -> None:
    p = argparse.ArgumentParser(description="Generate 5-fold OOF scores and positive rankings for a BAG2 embedding table.")
    p.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    p.add_argument("--table", type=Path, required=True)
    p.add_argument("--out-prefix", type=str, required=True)
    p.add_argument("--n-splits", type=int, default=5)
    args = p.parse_args()

    root = args.root
    table = args.table if args.table.is_absolute() else root / args.table
    out_dir = root / "model_development/results"
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(table, sep="\t").dropna().copy()
    df["label"] = df["label"].astype(int)
    feat_cols = [c for c in df.columns if c.startswith("emb_")]
    X = df[feat_cols].to_numpy(dtype=np.float32)
    y = df["label"].to_numpy(dtype=int)

    outer = StratifiedKFold(n_splits=args.n_splits, shuffle=True, random_state=42)
    oof_rows = []
    fold_rows = []
    for fold, (tri, tei) in enumerate(outer.split(X, y), start=1):
        (best_c1, best_c2), cv = tune_l1_l2(X[tri], y[tri])
        scaler = StandardScaler()
        xtr = scaler.fit_transform(X[tri])
        xte = scaler.transform(X[tei])
        nz = select_nonzero_l1(xtr, y[tri], best_c1)
        clf = LogisticRegression(
            C=best_c2,
            solver="lbfgs",
            max_iter=10000,
            class_weight="balanced",
            random_state=MODEL_RANDOM_STATE,
        )
        clf.fit(xtr[:, nz], y[tri])
        p = clf.predict_proba(xte[:, nz])[:, 1]
        logits = np.log(np.clip(p, 1e-8, 1 - 1e-8) / np.clip(1 - p, 1e-8, 1 - 1e-8))
        fold_rows.append({
            "fold": fold,
            "best_c1": float(best_c1),
            "best_c2": float(best_c2),
            "roc_auc": float(roc_auc_score(y[tei], p)),
            "pr_auc": float(average_precision_score(y[tei], p)),
            "n_test": int(len(tei)),
            "n_pos_test": int((y[tei] == 1).sum()),
            "n_neg_test": int((y[tei] == 0).sum()),
            **cv,
        })
        for idx, prob, logit in zip(tei, p, logits):
            oof_rows.append({
                "row_index": int(idx),
                "protein_id": str(df.iloc[idx]["protein_id"]),
                "label": int(df.iloc[idx]["label"]),
                "probability": float(prob),
                "logit": float(logit),
                "fold": fold,
            })

    oof = pd.DataFrame(oof_rows).sort_values("row_index")
    folds = pd.DataFrame(fold_rows)
    oof = oof.merge(df[["protein_id", "label"] + (["protein_name"] if "protein_name" in df.columns else [])].drop_duplicates(), on=["protein_id", "label"], how="left")
    pos_rank = oof.loc[oof["label"] == 1].sort_values(["probability", "logit"], ascending=False).reset_index(drop=True)
    pos_rank.insert(0, "rank", np.arange(1, len(pos_rank) + 1))

    prefix_path = out_dir / args.out_prefix
    prefix_path.parent.mkdir(parents=True, exist_ok=True)
    oof_path = prefix_path.parent / f"{prefix_path.name}_oof5_scores.tsv"
    folds_path = prefix_path.parent / f"{prefix_path.name}_oof5_fold_metrics.tsv"
    rank_path = prefix_path.parent / f"{prefix_path.name}_oof5_positive_rankings.tsv"
    summary_path = prefix_path.parent / f"{prefix_path.name}_oof5_summary.json"
    oof.to_csv(oof_path, sep="\t", index=False)
    folds.to_csv(folds_path, sep="\t", index=False)
    pos_rank.to_csv(rank_path, sep="\t", index=False)
    summary = {
        "oof_roc_auc": float(roc_auc_score(oof["label"], oof["probability"])),
        "oof_pr_auc": float(average_precision_score(oof["label"], oof["probability"])),
        "n_rows": int(len(oof)),
        "n_pos": int((oof["label"] == 1).sum()),
        "n_neg": int((oof["label"] == 0).sum()),
    }
    summary_path.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print(f"Wrote {oof_path}")
    print(f"Wrote {folds_path}")
    print(f"Wrote {rank_path}")
    print(f"Wrote {summary_path}")


if __name__ == "__main__":
    main()
