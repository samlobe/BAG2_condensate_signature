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


def tune_l1_l2(
    x_train: np.ndarray,
    y_train: np.ndarray,
    c1_values: Sequence[float],
    c2_values: Sequence[float],
    cv_folds: int,
) -> Tuple[Tuple[float, float], Dict[str, float]]:
    skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=123)
    best_pair = None
    best_key = (-np.inf, -np.inf)
    best_info: Dict[str, float] = {}

    for c1 in c1_values:
        for c2 in c2_values:
            prs: List[float] = []
            rocs: List[float] = []
            nz_sizes: List[int] = []
            for tri, vai in skf.split(x_train, y_train):
                xtr, xva = x_train[tri], x_train[vai]
                ytr, yva = y_train[tri], y_train[vai]
                scaler = StandardScaler()
                xtr = scaler.fit_transform(xtr)
                xva = scaler.transform(xva)
                nz = select_nonzero_l1(xtr, ytr, c1=c1)
                if len(nz) == 0:
                    continue
                nz_sizes.append(len(nz))
                l2 = LogisticRegression(
                    C=c2,
                    solver="lbfgs",
                    max_iter=10000,
                    class_weight="balanced",
                    random_state=MODEL_RANDOM_STATE,
                )
                l2.fit(xtr[:, nz], ytr)
                p = l2.predict_proba(xva[:, nz])[:, 1]
                prs.append(average_precision_score(yva, p))
                rocs.append(roc_auc_score(yva, p))
            if not prs:
                continue
            pr_mean = float(np.mean(prs))
            roc_mean = float(np.mean(rocs))
            key = (pr_mean, roc_mean)
            if key > best_key:
                best_key = key
                best_pair = (float(c1), float(c2))
                best_info = {
                    "cv_pr_auc_mean": pr_mean,
                    "cv_roc_auc_mean": roc_mean,
                    "cv_valid_folds": int(len(prs)),
                    "cv_mean_n_selected_features": float(np.mean(nz_sizes)) if nz_sizes else 0.0,
                }
    if best_pair is None:
        raise RuntimeError("No valid (C1, C2) found during CV.")
    return best_pair, best_info


def fit_full_artifact(df: pd.DataFrame, representation: str, input_kind: str, out_prefix: Path) -> None:
    feat_cols = [c for c in df.columns if c.startswith("emb_")]
    X = df.loc[:, feat_cols].to_numpy(dtype=np.float32)
    y = df["label"].to_numpy(dtype=int)

    (best_c1, best_c2), cv = tune_l1_l2(
        X,
        y,
        c1_values=[0.01, 0.1, 0.5],
        c2_values=[0.01, 0.1, 1.0],
        cv_folds=3,
    )

    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)
    nz = select_nonzero_l1(Xs, y, c1=best_c1)
    if len(nz) == 0:
        raise RuntimeError("L1 selected zero features on full training set.")

    l2 = LogisticRegression(
        C=best_c2,
        solver="lbfgs",
        max_iter=10000,
        class_weight="balanced",
        random_state=MODEL_RANDOM_STATE,
    )
    l2.fit(Xs[:, nz], y)
    p = l2.predict_proba(Xs[:, nz])[:, 1]

    artifact_npz = out_prefix.with_suffix('.npz')
    artifact_json = out_prefix.with_suffix('.json')

    np.savez_compressed(
        artifact_npz,
        scaler_mean=scaler.mean_.astype(np.float32),
        scaler_scale=scaler.scale_.astype(np.float32),
        selected_idx=nz.astype(np.int32),
        coef=l2.coef_[0].astype(np.float32),
        intercept=np.array([float(l2.intercept_[0])], dtype=np.float32),
    )

    summary = {
        "artifact_version": 1,
        "representation": representation,
        "input_kind": input_kind,
        "feature_columns": feat_cols,
        "selected_feature_columns": [feat_cols[i] for i in nz.tolist()],
        "best_c1": best_c1,
        "best_c2": best_c2,
        **cv,
        "train_roc_auc_fullfit": float(roc_auc_score(y, p)),
        "train_pr_auc_fullfit": float(average_precision_score(y, p)),
        "n_rows": int(len(df)),
        "n_pos": int((y == 1).sum()),
        "n_neg": int((y == 0).sum()),
        "n_selected_features": int(len(nz)),
        "artifact_npz": str(artifact_npz),
    }
    artifact_json.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print(f"Wrote {artifact_npz}")
    print(f"Wrote {artifact_json}")


def main() -> None:
    p = argparse.ArgumentParser(description="Train and save full-fit BAG2 ESM3 model artifacts.")
    p.add_argument("--seqstruct-tsv", type=Path, default=Path("model_development/data/processed/ifn_partition_fullprotein_esm3_seqstruct_keepall_le1800.tsv"))
    p.add_argument("--seq-tsv", type=Path, default=Path("model_development/data/processed/ifn_partition_fullprotein_esm3_sequence_batched_le1800.tsv"))
    p.add_argument("--out-dir", type=Path, default=Path("model_development/models"))
    p.add_argument("--seqstruct-out-prefix", type=str, default="bag2_ifn_partition_esm3_seqstruct_keepall_le1800_l1l2_fullfit")
    p.add_argument("--seq-out-prefix", type=str, default="bag2_ifn_partition_esm3_sequence_le1800_l1l2_fullfit")
    p.add_argument("--seqstruct-representation", type=str, default="ifn_partition_esm3_fullprotein_seqstruct_keepall_le1800")
    p.add_argument("--seq-representation", type=str, default="ifn_partition_esm3_fullprotein_sequence_le1800")
    args = p.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    df_struct = pd.read_csv(args.seqstruct_tsv, sep='\t').dropna(axis=0).copy()
    df_struct['label'] = df_struct['label'].astype(int)
    fit_full_artifact(
        df_struct,
        representation=args.seqstruct_representation,
        input_kind="sequence_plus_structure",
        out_prefix=args.out_dir / args.seqstruct_out_prefix,
    )

    df_seq = pd.read_csv(args.seq_tsv, sep='\t').dropna(axis=0).copy()
    df_seq['label'] = df_seq['label'].astype(int)
    fit_full_artifact(
        df_seq,
        representation=args.seq_representation,
        input_kind="sequence_only",
        out_prefix=args.out_dir / args.seq_out_prefix,
    )


if __name__ == '__main__':
    main()
