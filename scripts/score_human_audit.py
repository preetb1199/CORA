#!/usr/bin/env python
"""Score blinded human corruption-validity annotations and compute inter-annotator agreement (IAA).

Usage:
    # Single annotator (105 pairs, or pass multiple files for 210 pairs)
    python scripts/score_human_audit.py \
        --labels docs/human_audit/blinded_audit_sample_105_filled.csv \
        --key docs/human_audit/blinded_audit_key_DO_NOT_OPEN_BEFORE_LABELING.csv \
        --out results/human_audit_scored.csv

    # Combined 210-pair scoring (primary + expansion)
    python scripts/score_human_audit.py \
        --labels docs/human_audit/blinded_audit_sample_105_filled.csv \
                 docs/human_audit/blinded_audit_expansion_105_filled.csv \
        --key docs/human_audit/blinded_audit_key_DO_NOT_OPEN_BEFORE_LABELING.csv \
              docs/human_audit/blinded_audit_expansion_key_DO_NOT_OPEN_BEFORE_LABELING.csv \
        --out results/human_audit_210_scored.csv

    # Dual annotators (computes Cohen's kappa, Gwet's AC1, and exports adjudication sheet)
    python scripts/score_human_audit.py \
        --labels rater1.csv --labels-b rater2.csv \
        --key docs/human_audit/blinded_audit_key_DO_NOT_OPEN_BEFORE_LABELING.csv \
        --out results/human_audit_scored.csv \
        --adjudicate results/human_audit_disagreements.csv
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cora.stats import wilson  # noqa: E402
from cora.utils import atomic_write_text, write_json  # noqa: E402

RATING_COLS = ["fluent_0_1", "corruption_as_described_0_1", "preserves_ground_truth_0_1"]


def _clean_binary(series: pd.Series) -> pd.Series:
    s = pd.to_numeric(series, errors="coerce")
    return s.where(s.isin([0, 1]))


def cohen_kappa(a: np.ndarray, b: np.ndarray) -> float:
    a, b = np.asarray(a, int), np.asarray(b, int)
    if len(a) == 0:
        return float("nan")
    po = float(np.mean(a == b))
    p1 = float(np.mean(a == 1))
    q1 = float(np.mean(b == 1))
    pe = p1 * q1 + (1.0 - p1) * (1.0 - q1)
    if abs(1.0 - pe) < 1e-12:
        return 1.0 if po == 1.0 else 0.0
    return float((po - pe) / (1.0 - pe))


def gwet_ac1(a: np.ndarray, b: np.ndarray) -> float:
    """Gwet's AC1 (robust to prevalence paradox when positive rating rate is near 1.0)."""
    a, b = np.asarray(a, int), np.asarray(b, int)
    if len(a) == 0:
        return float("nan")
    po = float(np.mean(a == b))
    pi = 0.5 * (float(np.mean(a == 1)) + float(np.mean(b == 1)))
    pe = 2.0 * pi * (1.0 - pi)
    if abs(1.0 - pe) < 1e-12:
        return 1.0 if po == 1.0 else 0.0
    return float((po - pe) / (1.0 - pe))


def score_single(df: pd.DataFrame, alpha: float = 0.05) -> pd.DataFrame:
    rows = []
    for scope, group_cols in [("cell", ["track", "family"]), ("family", ["family"]), ("track", ["track"]), ("overall", [])]:
        groups = [(("all",), df)] if not group_cols else list(df.groupby(group_cols, sort=True))
        for gkey, g in groups:
            if not isinstance(gkey, tuple):
                gkey = (gkey,)
            row: dict[str, object] = {
                "scope": scope,
                "track": gkey[0] if scope in ("cell", "track") else "all",
                "family": gkey[1] if scope == "cell" else (gkey[0] if scope == "family" else "all"),
                "n_labeled": int(len(g)),
            }
            for col in RATING_COLS:
                if col not in g.columns:
                    continue
                valid = g[col].dropna().astype(int)
                k, n = int(valid.sum()), int(len(valid))
                est, lo, hi = wilson(k, n, alpha)
                short = col.replace("_0_1", "")
                row[f"{short}_k"] = k
                row[f"{short}_n"] = n
                row[short] = est
                row[f"{short}_lo"] = lo
                row[f"{short}_hi"] = hi
            rows.append(row)
    return pd.DataFrame(rows)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--labels", nargs="+", required=True, help="One or more filled blinded annotation CSVs (rater A)")
    ap.add_argument("--labels-b", nargs="+", help="Optional second rater CSV(s) for IAA & adjudication")
    ap.add_argument("--key", nargs="+", required=True, help="One or more unblinding key CSVs mapping blind_id -> track, family")
    ap.add_argument("--out", required=True, help="Output scored summary CSV path")
    ap.add_argument("--adjudicate", help="Optional output CSV listing rater A vs B disagreements")
    ap.add_argument("--alpha", type=float, default=0.05)
    args = ap.parse_args()

    key = pd.concat([pd.read_csv(p) for p in args.key], ignore_index=True).drop_duplicates(subset=["blind_id"])
    a = pd.concat([pd.read_csv(p) for p in args.labels], ignore_index=True).drop_duplicates(subset=["blind_id"])
    for c in RATING_COLS:
        if c in a.columns:
            a[c] = _clean_binary(a[c])
    merged = key.merge(a, on="blind_id", how="inner")
    labeled = merged[merged["fluent_0_1"].notna() & merged["corruption_as_described_0_1"].notna()].copy()
    if not len(labeled):
        raise SystemExit("No completed annotations found in --labels (fill 0/1 values first).")

    scored = score_single(labeled, args.alpha)
    out_path = Path(args.out)
    atomic_write_text(scored.to_csv(index=False), out_path)

    iaa_report: dict[str, object] = {"n_labeled_rater_a": int(len(labeled)), "n_key_total": int(len(key))}
    if args.labels_b:
        b = pd.concat([pd.read_csv(p) for p in args.labels_b], ignore_index=True).drop_duplicates(subset=["blind_id"])
        for c in RATING_COLS:
            if c in b.columns:
                b[c] = _clean_binary(b[c])
        ab = labeled.merge(b[["blind_id"] + [c for c in RATING_COLS if c in b.columns]],
                           on="blind_id", suffixes=("_a", "_b"))
        iaa_cols = {}
        disagree_mask = np.zeros(len(ab), dtype=bool)
        for c in RATING_COLS:
            ca, cb = f"{c}_a", f"{c}_b"
            if ca in ab.columns and cb in ab.columns:
                sub = ab[ab[ca].notna() & ab[cb].notna()]
                va, vb = sub[ca].astype(int).to_numpy(), sub[cb].astype(int).to_numpy()
                iaa_cols[c] = {
                    "n_overlap": int(len(sub)),
                    "percent_agreement": float(np.mean(va == vb)) if len(sub) else float("nan"),
                    "cohen_kappa": cohen_kappa(va, vb),
                    "gwet_ac1": gwet_ac1(va, vb),
                }
                disagree_mask |= (ab[ca].notna() & ab[cb].notna() & (ab[ca] != ab[cb])).to_numpy()
        iaa_report["iaa"] = iaa_cols
        iaa_report["n_disagreements"] = int(disagree_mask.sum())
        if args.adjudicate:
            atomic_write_text(ab.loc[disagree_mask].to_csv(index=False), Path(args.adjudicate))

    write_json(iaa_report, out_path.with_suffix(".iaa.json"))
    print(json.dumps(iaa_report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
