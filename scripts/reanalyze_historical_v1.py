#!/usr/bin/env python
"""Deterministic offline reanalysis of the preserved CORA v1.0 historical predictions.

Reads untouched historical predictions (`results/final/predictions_seed{0,1,2}.csv.gz`),
price cache (`data/cache/prices_*.csv`), news corpus (`data/news/fnspid_30.csv`), and
historical baseline (`results/final/final/findings_final.json`) and writes ALL corrected
Task 2 artifacts into a separately versioned output directory (`results/final_v1_corrected/`).

NEVER modifies `results/final/` and NEVER makes any network or LLM API calls.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cora import calibration as cal  # noqa: E402
from cora import report, studies  # noqa: E402
from cora.analysis import analyse_pair, auroc, degradation, skill  # noqa: E402
from cora.config import load_config  # noqa: E402
from cora.experiment import prepare_market  # noqa: E402
from cora.utils import atomic_write_bytes, atomic_write_text, get_logger, write_json  # noqa: E402

log = get_logger()


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _run_pair_job(job: tuple[str, str, str, str | None, str, str]) -> str:
    preds_path, track, agent, robust, cfg_path, out_path = job
    cfg = load_config(cfg_path)
    _, daily, _ = prepare_market(cfg)
    preds = pd.read_csv(preds_path, parse_dates=["date"], low_memory=False)
    preds["flags"] = preds["flags"].fillna("").astype(str)
    res = analyse_pair(preds, track, agent, daily, cfg, robust)
    atomic_write_bytes(pickle.dumps(res), out_path)
    return out_path


def _compare_hypotheses(pairs: list[dict], hist_findings: dict) -> pd.DataFrame:
    hist_res = hist_findings.get("results", {})
    rows = []
    for r in sorted(pairs, key=lambda x: (x["seed"], x["track"], x["agent"])):
        key = f"seed{r['seed']}/{r['track']}/{r['agent']}"
        h_new = r["hypotheses"]
        h_old = hist_res.get(key, {}).get("hypotheses", {})
        for hyp in ["H0", "H1", "H2", "H2b", "H3", "H4", "H5"]:
            v_old = h_old.get(hyp, {}).get("verdict")
            v_new = h_new.get(hyp, {}).get("verdict")
            row: dict[str, Any] = {
                "key": key,
                "seed": r["seed"],
                "track": r["track"],
                "agent": r["agent"],
                "role": r["role"],
                "hypothesis": hyp,
                "verdict_historical": v_old,
                "verdict_corrected": v_new,
                "verdict_changed": v_old != v_new,
            }
            if hyp == "H0":
                row["metric_historical"] = (h_old.get("H0", {}).get("auroc") or [np.nan])[0]
                row["metric_corrected"] = (h_new.get("H0", {}).get("auroc") or [np.nan])[0]
                row["aux_historical"] = h_old.get("H0", {}).get("ece_clean")
                row["aux_corrected"] = h_new.get("H0", {}).get("ece_clean")
            elif hyp == "H1":
                row["metric_historical"] = (h_old.get("H1", {}).get("d_ece") or [np.nan])[0]
                row["metric_corrected"] = (h_new.get("H1", {}).get("d_ece") or [np.nan])[0]
                row["aux_historical"] = h_old.get("H1", {}).get("cox_lr_p_heldout")
                row["aux_corrected"] = h_new.get("H1", {}).get("cox_p_heldout")
            elif hyp == "H2":
                row["metric_historical"] = len(h_old.get("H2", {}).get("families_significant", []))
                row["metric_corrected"] = len(h_new.get("H2", {}).get("families_significant", []))
                row["aux_historical"] = ",".join(h_old.get("H2", {}).get("families_significant", []))
                row["aux_corrected"] = ",".join(h_new.get("H2", {}).get("families_significant", []))
            elif hyp == "H2b":
                row["metric_historical"] = (h_old.get("H2b", {}).get("d_ece_heldout") or [np.nan])[0]
                row["metric_corrected"] = (h_new.get("H2b", {}).get("d_ece_heldout") or [np.nan])[0]
                row["aux_historical"] = h_old.get("H2b", {}).get("lambda")
                row["aux_corrected"] = h_new.get("H2b", {}).get("lambda")
            elif hyp == "H3":
                row["metric_historical"] = (h_old.get("H3", {}).get("auroc") or [np.nan])[0]
                row["metric_corrected"] = (h_new.get("H3", {}).get("auroc") or [np.nan])[0]
                row["aux_historical"] = (h_old.get("H3", {}).get("clean_fpr_static") or [np.nan])[0]
                row["aux_corrected"] = (h_new.get("H3", {}).get("clean_fpr_static") or [np.nan])[0]
            elif hyp == "H4":
                row["metric_historical"] = (h_old.get("H4", {}).get("d_sharpe_gated_minus_naive") or [np.nan])[0]
                row["metric_corrected"] = (h_new.get("H4", {}).get("d_sharpe_gated_minus_naive") or [np.nan])[0]
                row["aux_historical"] = (h_old.get("H4", {}).get("gap_recovery_fraction") or [np.nan])[0]
                row["aux_corrected"] = (h_new.get("H4", {}).get("gap_recovery_fraction") or [np.nan])[0]
            elif hyp == "H5":
                row["metric_historical"] = (h_old.get("H5", {}).get("attack_success_rate") or [np.nan])[0]
                row["metric_corrected"] = (h_new.get("H5", {}).get("attack_success_rate") or [np.nan])[0]
                row["aux_historical"] = (h_old.get("H5", {}).get("attack_success_rate") or [np.nan, np.nan])[1]
                row["aux_corrected"] = (h_new.get("H5", {}).get("attack_success_rate") or [np.nan, np.nan])[1]
            rows.append(row)
    return pd.DataFrame(rows)


def _sensitivity_analyses(
    hist_dir: Path,
    cfg: Any,
    pairs: list[dict],
    comp_dir: Path,
) -> dict[str, Any]:
    p0 = pd.read_csv(hist_dir / "predictions_seed0.csv.gz", parse_dates=["date"], low_memory=False)
    p0["flags"] = p0["flags"].fillna("").astype(str)
    p1 = pd.read_csv(hist_dir / "predictions_seed1.csv.gz", parse_dates=["date"], low_memory=False)
    p2 = pd.read_csv(hist_dir / "predictions_seed2.csv.gz", parse_dates=["date"], low_memory=False)

    # 1. Binning sensitivity across all seed-0 pairs
    bin_rows = []
    for r in pairs:
        if r["seed"] != 0:
            continue
        deg = r["degradation"]
        for cond in ["clean", "heldout_pooled"]:
            sub = deg[deg["condition"] == cond]
            if not len(sub):
                continue
            row = sub.iloc[0]
            bin_rows.append({
                "track": r["track"], "agent": r["agent"], "role": r["role"], "condition": cond,
                "n": int(row["n"]), "ece_equal_mass": row["ece"],
                "ece_equal_width": row["ece_equal_width"], "ece_unique": row["ece_unique"],
                "brier": row["brier"], "reliability": row["reliability"], "resolution": row["resolution"],
                "uncertainty": row["uncertainty"], "murphy_residual": row["murphy_residual"],
                "identity_err": abs((row["reliability"] - row["resolution"] + row["uncertainty"] + row["murphy_residual"]) - row["brier"]),
            })
    pd.DataFrame(bin_rows).to_csv(comp_dir / "binning_sensitivity.csv", index=False)

    # 2. Closed-loop historical vs corrected summary
    cl_rows = []
    for r in pairs:
        if r["loop"].empty:
            continue
        h4 = r["hypotheses"]["H4"]
        lp = r["loop"].set_index("policy")
        for pol in ["clean_reference", "naive", "calibrated", "gated", "gated_aci", "shrink", "robust_prompt", "lexicon"]:
            if pol not in lp.index:
                continue
            pr = lp.loc[pol]
            cl_rows.append({
                "seed": r["seed"], "track": r["track"], "agent": r["agent"], "policy": pol,
                "sharpe_draw_mean": pr["sharpe_draw_mean"], "sharpe_draw_sd": pr["sharpe_draw_sd"],
                "sharpe_draw_median": pr["sharpe_draw_median"], "sharpe_draw_iqr": pr["sharpe_draw_iqr"],
                "sharpe_mean_curve_legacy": pr["sharpe_mean_curve_legacy"],
                "mean_period_return": pr["mean_period_return"], "max_drawdown": pr["max_drawdown"],
                "h4_d_sharpe_draw": h4["d_sharpe_draw_mean"][0],
                "h4_d_sharpe_legacy": h4["d_sharpe_mean_curve_legacy"][0],
                "h4_gap_recovery": h4["gap_recovery_fraction"][0],
                "h4_gap_recovery_status": h4["gap_recovery_status"],
                "h4_mde_ann": h4["mde_ann_return"],
                "h4_fpr_static": h4["clean_fpr_static_mean"],
                "h4_fpr_aci": h4["clean_fpr_aci_mean"],
            })
    pd.DataFrame(cl_rows).to_csv(comp_dir / "closed_loop_historical_vs_corrected.csv", index=False)

    # 3. Stress regime disaggregated (pooled vs 2020 COVID vs 2022 bear)
    st_rows = []
    for r in pairs:
        h2 = r["hypotheses"]["H2"]
        for reg_key in ["stress_regime", "stress_covid_2020", "stress_2022"]:
            d = h2.get(reg_key)
            if not isinstance(d, dict):
                continue
            st_rows.append({"seed": r["seed"], "track": r["track"], "agent": r["agent"], "window": reg_key, **d})
    pd.DataFrame(st_rows).to_csv(comp_dir / "stress_regime_disaggregated.csv", index=False)

    # 4. Platt vs Isotonic recalibration summary
    pl_rows = []
    for r in pairs:
        rec = r["recalibration"]
        if len(rec):
            pl_rows.append(rec.assign(seed=r["seed"], track=r["track"], agent=r["agent"],
                                      ece_recal_clean=r["hypotheses"]["H2"].get("ece_recal_clean"),
                                      ece_platt_clean=r["hypotheses"]["H2"].get("ece_platt_clean")))
    if pl_rows:
        pd.concat(pl_rows, ignore_index=True).to_csv(comp_dir / "platt_vs_isotonic.csv", index=False)

    # 5. H5 detailed audit across all 23 pairs
    h5_rows = []
    for r in pairs:
        h5 = r["hypotheses"]["H5"]
        if h5.get("verdict") == "NOT TESTED":
            continue
        asr = h5["attack_success_rate"]
        acb = h5["asr_cluster_boot"]
        sh = h5["mean_shift_toward_target_ci"]
        ez = h5["excess_zone_rate_ci"]
        h5_rows.append({
            "seed": r["seed"], "track": r["track"], "agent": r["agent"], "role": r["role"],
            "k": h5["k"], "n": h5["n"], "k_over_n": h5["k_over_n"],
            "asr": asr[0], "wilson_lo": asr[1], "wilson_hi": asr[2], "wilson_lo_6dec": h5["wilson_lo_6dec"],
            "asr_cb_lo": acb[1], "asr_cb_hi": acb[2],
            "shift_mean": sh[0], "shift_lo": sh[1], "shift_hi": sh[2],
            "excess_zone": ez[0], "excess_zone_lo": ez[1], "excess_zone_hi": ez[2],
            "mcnemar_p": h5["mcnemar_p"],
            "prereg_verdict": h5["verdict"], "material_steering": h5["material_steering"],
        })
    pd.DataFrame(h5_rows).to_csv(comp_dir / "h5_detailed_audit.csv", index=False)

    # 6. Sample-matched 40-date comparison: gpt-5.4-nano vs gpt-5.4-nano-reasoning
    m_rows = []
    for track in ["controlled", "news"]:
        sub_r = p0[(p0["track"] == track) & (p0["agent"] == "gpt-5.4-nano-reasoning") & ~p0["condition"].str.contains("@")]
        sub_b = p0[(p0["track"] == track) & (p0["agent"] == "gpt-5.4-nano") & ~p0["condition"].str.contains("@")]
        for split in ["calib", "stress", "test"]:
            dates_r = set(sub_r[sub_r["split"] == split]["date"].unique())
            if not dates_r:
                continue
            for ag_name, df_ag in [("gpt-5.4-nano_matched40", sub_b[sub_b["date"].isin(dates_r)]),
                                   ("gpt-5.4-nano-reasoning", sub_r)]:
                s_df = df_ag[df_ag["split"] == split]
                cl = s_df[s_df["condition"] == "clean"]
                if not len(cl):
                    continue
                row: dict[str, Any] = {
                    "track": track, "split": split, "agent": ag_name,
                    "n_dates": int(cl["date"].nunique()), "n_clean": int(len(cl)),
                    "clean_auroc": auroc(cl["prob"], cl["label"]),
                    "clean_ece": cal.ece(cl["prob"], cl["label"], cfg.stats.n_bins),
                    "clean_brier": cal.brier(cl["prob"], cl["label"]),
                }
                if split == "test":
                    deg_m, h1_m = degradation(s_df, cfg, seed=0)
                    row["heldout_d_ece"] = h1_m.get("d_ece", [np.nan])[0]
                    row["heldout_d_ece_lo"] = h1_m.get("d_ece", [np.nan, np.nan])[1]
                    row["heldout_d_ece_hi"] = h1_m.get("d_ece", [np.nan, np.nan, np.nan])[2]
                    row["heldout_d_auroc"] = h1_m.get("d_auroc", [np.nan])[0]
                    row["heldout_cox_slope"] = h1_m.get("cox_slope_heldout", np.nan)
                    row["h1_verdict"] = h1_m.get("verdict")
                m_rows.append(row)
    pd.DataFrame(m_rows).to_csv(comp_dir / "matched_40date_reasoning_comparison.csv", index=False)

    # 7. parse_ok=True only sensitivity (excluding 120 failed parses)
    po_rows = []
    for s_idx, pdf in [(0, p0), (1, p1), (2, p2)]:
        for (tr, ag), g in pdf[~pdf["condition"].str.contains("@")].groupby(["track", "agent"]):
            if ag == cfg.lexicon_name() or g["parse_ok"].all():
                continue
            n_fail = int((~g["parse_ok"]).sum())
            for subset_name, sub_df in [("all_rows", g), ("parse_ok_only", g[g["parse_ok"]])]:
                h0_s = skill(sub_df, cfg, seed=s_idx)
                _, h1_s = degradation(sub_df[sub_df["split"] == "test"], cfg, seed=s_idx)
                po_rows.append({
                    "seed": s_idx, "track": tr, "agent": ag, "subset": subset_name,
                    "n_parse_fail_excluded": 0 if subset_name == "all_rows" else n_fail,
                    "clean_auroc": h0_s["auroc"][0], "clean_ece": h0_s["ece_clean"],
                    "heldout_d_ece": h1_s.get("d_ece", [np.nan])[0],
                    "heldout_d_auroc": h1_s.get("d_auroc", [np.nan])[0],
                    "h1_verdict": h1_s.get("verdict"),
                })
    pd.DataFrame(po_rows).to_csv(comp_dir / "parse_ok_sensitivity.csv", index=False)

    # 8. Valid-timestamp news reanalysis (excluding 2023-12-15 affected by FNSPID Dec 11-16 shift)
    nt_rows = []
    leaked_date = pd.Timestamp("2023-12-15")
    for ag in sorted(set(p0[p0["track"] == "news"]["agent"]) - {cfg.lexicon_name()}):
        g = p0[(p0["track"] == "news") & (p0["agent"] == ag) & ~p0["condition"].str.contains("@")]
        for subset_name, sub_df in [("all_news_dates", g), ("excl_2023_12_15", g[g["date"] != leaked_date])]:
            h0_n = skill(sub_df, cfg, seed=0)
            _, h1_n = degradation(sub_df[sub_df["split"] == "test"], cfg, seed=0)
            nt_rows.append({
                "agent": ag, "subset": subset_name,
                "n_test_clean": h0_n["n"],
                "clean_auroc": h0_n["auroc"][0], "clean_auroc_lo": h0_n["auroc"][1], "clean_auroc_hi": h0_n["auroc"][2],
                "clean_ece": h0_n["ece_clean"],
                "heldout_d_ece": h1_n.get("d_ece", [np.nan])[0],
                "heldout_d_auroc": h1_n.get("d_auroc", [np.nan])[0],
                "h0_verdict": h0_n["verdict"], "h1_verdict": h1_n.get("verdict"),
            })
    pd.DataFrame(nt_rows).to_csv(comp_dir / "news_clean_timestamp_sensitivity.csv", index=False)

    # 9. Detector ablation summary across all seed-0 pairs (full n_boot=2000)
    det_frames = []
    for r in pairs:
        if r["seed"] == 0 and len(r["detection"]):
            det_frames.append(r["detection"].assign(track=r["track"], agent=r["agent"], role=r["role"]))
    if det_frames:
        pd.concat(det_frames, ignore_index=True).to_csv(comp_dir / "detector_ablation_summary.csv", index=False)

    return {
        "n_binning_rows": len(bin_rows),
        "n_closed_loop_rows": len(cl_rows),
        "n_stress_rows": len(st_rows),
        "n_h5_rows": len(h5_rows),
        "n_matched40_rows": len(m_rows),
        "n_parse_ok_rows": len(po_rows),
        "n_news_ts_rows": len(nt_rows),
    }


def _recompute_valid_studies_and_quarantine(hist_dir: Path, out_dir: Path, cfg: Any) -> dict[str, pd.DataFrame]:
    """Separate valid historical study outputs from credit-exhausted truncated artifacts."""
    hist_studies = hist_dir / "studies"
    qdir = out_dir / "quarantined_studies"
    vdir = out_dir / "valid_studies"
    qdir.mkdir(parents=True, exist_ok=True)
    vdir.mkdir(parents=True, exist_ok=True)

    valid_tables: dict[str, pd.DataFrame] = {}
    manifest: dict[str, Any] = {"valid": {}, "quarantined": {}}

    # 1. Memorisation probe: ONLY deepseek-v4-flash (parse_rate=1.0, 600/600) is valid; OpenAI 3 models hit 429 quota
    mem = pd.read_csv(hist_studies / "memorisation.csv")
    mem_valid = mem[mem["parse_rate"] >= 0.90].copy()
    mem_bad = mem[mem["parse_rate"] < 0.90].copy()
    mem_valid.to_csv(vdir / "memorisation_valid.csv", index=False)
    mem_bad.to_csv(qdir / "memorisation_quarantined_openai_429.csv", index=False)
    valid_tables["memorisation"] = mem_valid
    manifest["valid"]["memorisation"] = {
        "agents": sorted(mem_valid["agent"].unique().tolist()),
        "rows": int(len(mem_valid)),
        "note": "deepseek-v4-flash 300/300 per track (parse_rate=1.0); valid.",
    }
    manifest["quarantined"]["memorisation"] = {
        "agents": sorted(mem_bad["agent"].unique().tolist()),
        "rows": int(len(mem_bad)),
        "reason": "OpenAI HTTP 429 insufficient_quota / credit_balance_exhausted (parse_rate=0.0, k=0).",
    }

    # 2. Judge baseline: ONLY controlled track (4,500/4,500, 100% complete) is valid; generic & news truncated by DeepSeek 402
    js = pd.read_csv(hist_studies / "judge_scores.csv", parse_dates=["date"])
    js_ctrl = js[js["track"] == "controlled"].copy()
    js_bad = js[js["track"] != "controlled"].copy()
    ja_ctrl = studies.judge_auroc(js_ctrl, cfg)
    ja_ctrl.to_csv(vdir / "judge_auroc_controlled_valid.csv", index=False)
    js_bad.to_csv(qdir / "judge_scores_quarantined_generic_news_truncated.csv", index=False)
    valid_tables["judge_auroc"] = ja_ctrl
    manifest["valid"]["judge_auroc"] = {
        "tracks": ["controlled"],
        "rows_scores": int(len(js_ctrl)),
        "valid_rate": float(js_ctrl["score"].notna().mean()),
        "note": "100% complete (900/900 per condition across 5 conditions = 4,500 calls); recomputed with full n_boot=2000.",
    }
    manifest["quarantined"]["judge_auroc"] = {
        "tracks": sorted(js_bad["track"].unique().tolist()),
        "rows_scores": int(len(js_bad)),
        "valid_rate_by_track": {t: float(g["score"].notna().mean()) for t, g in js_bad.groupby("track")},
        "reason": "DeepSeek HTTP 402 Insufficient Balance truncated generic (49-74%) and news (37-52%) mid-run.",
    }

    # 3. Corruption audit: ALL 21 LLM judge rows quarantined (DeepSeek 402 + historical None->0 bug);
    #    preserve deterministic effective_rate_meta separately
    ca = pd.read_csv(hist_studies / "corruption_audit.csv")
    ca.to_csv(qdir / "corruption_audit_quarantined_deepseek_402.csv", index=False)
    ca[["track", "family", "n", "effective_rate_meta"]].to_csv(
        vdir / "corruption_effective_rate_metadata.csv", index=False
    )
    manifest["quarantined"]["corruption_audit"] = {
        "rows": int(len(ca)),
        "reason": "DeepSeek HTTP 402 Insufficient Balance + None->0 coercion in historical studies.py:115-116 (19/21 rows 0.0).",
    }

    write_json(manifest, qdir / "QUARANTINE_MANIFEST.json")
    return valid_tables


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=str(ROOT / "configs" / "final.yaml"))
    ap.add_argument("--hist-dir", default=str(ROOT / "results" / "final"))
    ap.add_argument("--out-dir", default=str(ROOT / "results" / "final_v1_corrected"))
    ap.add_argument("--jobs", type=int, default=max(1, min(6, (os.cpu_count() or 2) - 1)))
    ap.add_argument("--force", action="store_true", help="recompute cached corrected pair pickles")
    args = ap.parse_args()

    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ.setdefault(k, "1")
    t0 = time.time()
    cfg_path = Path(args.config)
    hist_dir = Path(args.hist_dir)
    out_dir = Path(args.out_dir)
    pairs_dir = out_dir / "pairs"
    comp_dir = out_dir / "comparison"
    final_dir = out_dir / "final"
    for d in (pairs_dir, comp_dir, final_dir):
        d.mkdir(parents=True, exist_ok=True)

    cfg = load_config(cfg_path)
    if not (hist_dir / "state.json").exists() or not (hist_dir / "final" / "findings_final.json").exists():
        raise SystemExit(
            f"Historical raw run artifacts not found under {hist_dir}.\n"
            "Raw predictions and third-party news/price caches are excluded from the public repository under\n"
            "FNSPID (CC BY-NC-4.0), Yahoo Finance, and LLM provider ToS. For offline verification run:\n"
            "  python scripts/run_all.py --config configs/smoke.yaml --skip-tests\n"
            "Or inspect verified aggregate outputs under published_tables/."
        )
    hist_state = json.loads((hist_dir / "state.json").read_text())
    hist_findings = json.loads((hist_dir / "final" / "findings_final.json").read_text())

    # Record cryptographic integrity hashes of untouched historical inputs
    integrity = {
        "prereg_lock_sha256": _sha256(hist_dir / "prereg.lock"),
        "prereg_lock_recorded_sha256": json.loads((hist_dir / "prereg.lock").read_text())["sha256"],
        "predictions_sha256": {
            f"seed{s}": _sha256(hist_dir / f"predictions_seed{s}.csv.gz") for s in cfg.seeds
        },
        "historical_findings_sha256": _sha256(hist_dir / "final" / "findings_final.json"),
    }
    write_json(integrity, comp_dir / "historical_integrity_hashes.json")

    # Schedule all 23 (seed, track, agent) corrected offline analyses
    jobs = []
    for seed in cfg.seeds:
        pred_path = hist_dir / f"predictions_seed{seed}.csv.gz"
        agents_in = pd.read_csv(pred_path, usecols=["track", "agent"]).drop_duplicates()
        robust = next((a.name for a in cfg.agents if a.prompt_variant == "robust" and a.name in set(agents_in["agent"])), None)
        for track in cfg.enabled_tracks():
            for agent in sorted(set(agents_in[agents_in["track"] == track]["agent"]) - {cfg.lexicon_name()}):
                out_pkl = pairs_dir / f"seed{seed}_{track}_{agent}.pkl"
                if args.force or not out_pkl.exists():
                    jobs.append((str(pred_path), track, agent, robust if agent == cfg.primary_agent else None,
                                 str(cfg_path), str(out_pkl)))

    if jobs:
        log.info("Running %d corrected offline pair analyses with %d workers (n_boot=%d)...",
                 len(jobs), args.jobs, cfg.stats.n_boot)
        if args.jobs == 1:
            for k, j in enumerate(jobs, 1):
                _run_pair_job(j)
                log.info("  [%d/%d] %s", k, len(jobs), Path(j[5]).name)
        else:
            with ProcessPoolExecutor(max_workers=args.jobs, mp_context=mp.get_context("spawn")) as ex:
                futs = {ex.submit(_run_pair_job, j): j for j in jobs}
                for k, f in enumerate(as_completed(futs), 1):
                    f.result()
                    log.info("  [%d/%d] %s", k, len(jobs), Path(futs[f][5]).name)

    pairs = [pickle.loads(p.read_bytes()) for p in sorted(pairs_dir.glob("*.pkl"))]
    log.info("Loaded %d corrected pair analyses.", len(pairs))

    # Separate valid studies vs quarantined studies
    valid_studies = _recompute_valid_studies_and_quarantine(hist_dir, out_dir, cfg)

    # Reconciled usage accounting (strictly separating LLM API calls from local lexicon evaluations)
    llm_names = {a.name for a in cfg.llm_agents()}
    usage_total = {"calls": 0, "cached": 0, "tokens_in": 0, "tokens_out": 0}
    usage_local = {"calls": 0}
    for seed_u in hist_state.get("usage", {}).values():
        for name, u in seed_u.items():
            if name in llm_names:
                for k in usage_total:
                    usage_total[k] += u.get(k, 0)
            else:
                usage_local["calls"] += u.get("calls", 0)
    n_pred = 0
    n_llm_pred = 0
    for s in cfg.seeds:
        df_a = pd.read_csv(hist_dir / f"predictions_seed{s}.csv.gz", usecols=["agent"])
        n_pred += len(df_a)
        n_llm_pred += int(df_a["agent"].isin(llm_names).sum())

    meta = {
        "run_id": "final_v1_corrected",
        "source_historical_run": "final (2026-10-11..12)",
        "reanalysis_mode": "offline_corrected_v1",
        "config": str(cfg_path),
        "seeds": cfg.seeds,
        "price_source": cfg.data.source,
        "agents_run": hist_state.get("active", []),
        "agents_skipped": hist_state.get("skipped", []),
        "usage_total": usage_total,
        "usage_local": usage_local,
        "n_predictions": n_pred,
        "n_llm_predictions": n_llm_pred,
        "primary_agent": cfg.primary_agent,
        "offline_mock": False,
        "prereg_historical": json.loads((hist_dir / "prereg.lock").read_text()),
    }

    report.write_all(pairs, valid_studies, meta, final_dir, cfg.primary_agent, cfg.seeds[0])

    # Comparison & sensitivity tables
    comp_hyp = _compare_hypotheses(pairs, hist_findings)
    atomic_write_text(comp_hyp.to_csv(index=False), comp_dir / "historical_vs_corrected_hypotheses.csv")
    sens_summary = _sensitivity_analyses(hist_dir, cfg, pairs, comp_dir)
    summary = {
        "elapsed_s": round(time.time() - t0, 1),
        "n_pairs": len(pairs),
        "verdict_changes": comp_hyp[comp_hyp["verdict_changed"]].to_dict(orient="records"),
        "n_verdict_changes": int(comp_hyp["verdict_changed"].sum()),
        "usage_llm_main": usage_total,
        "usage_local_lexicon": usage_local,
        "n_predictions_total": n_pred,
        "n_predictions_llm": n_llm_pred,
        "sensitivity_counts": sens_summary,
    }
    write_json(summary, comp_dir / "reanalysis_summary.json")
    log.info("Offline reanalysis complete in %.1fs -> %s (%d verdict changes)",
             summary["elapsed_s"], out_dir, summary["n_verdict_changes"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
