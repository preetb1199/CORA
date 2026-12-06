#!/usr/bin/env python
"""Comprehensive statistical analysis for CORA v1.0 supplementary studies (EXP-S1, S2, S3, and offline S4).

Computes:
- EXP-S1 (Memorisation Probes):
  * Model-specific denominators, parse rates, Wilson 95% CIs, exact binomial p-values, Holm adjustments.
  * Causal pre-cutoff vs post-cutoff test for gpt-4o-mini (Fisher's exact test, cutoff 2023-10-01).
  * Year-prediction distribution & balanced accuracy / macro-F1 to separate default-year bias from recall.
  * Cross-model item-level agreement (pairwise exact agreement, Cohen's kappa, Gwet's AC1) & headline-count
    stratification separating genuine memorisation from residual linguistic/sector cues.
- EXP-S2 (LLM Judge Failure Detector):
  * Full n_boot=2000 date-clustered bootstrap AUROC & 95% CIs across all 3 tracks (controlled, generic, news)
    for DeepSeek-V4-Flash (30 dates) + cross-family Gemini 2.5 Flash-Lite (10 dates).
  * Paired date-clustered bootstrap difference (DeepSeek vs Gemini on matched 10 dates) + comparison vs
    proposed_gbm, flags_only, and confidence_only from results/final_v1_corrected/.
- EXP-S3 (Automated Corruption Validity Audit):
  * Full 2,100-pair DeepSeek table (3 tracks x 7 families) with Wilson 95% CIs, parse rates, effective_rate_meta.
  * Cross-family inter-model agreement (DeepSeek vs Gemini: exact agreement, Cohen's kappa, Gwet's AC1) on
    the exact 105-pair blinded human audit sample.
  * 315-pair rich 4-criterion diagnostic audit (fluent, as_described, preserves_ground_truth,
    free_of_obvious_artifacts) with Wilson 95% CIs and failure-mode categorization.
- EXP-S4 (Offline Matched-40d Reasoning Comparison, $0.00):
  * Exact matched-date comparison of gpt-5.4-nano (reasoning_effort=none) vs gpt-5.4-nano-reasoning (low)
    on identical 40-date windows across controlled, generic, and news (eliminating the 75d vs 40d confounder)
    with paired date-clustered bootstrap CIs for dAUROC, dECE, and dBrier.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import binomtest, fisher_exact

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cora import calibration as cal  # noqa: E402
from cora.analysis import auroc  # noqa: E402
from cora.config import load_config  # noqa: E402
from cora.stats import cluster_bootstrap, holm, wilson  # noqa: E402
from cora.utils import write_json  # noqa: E402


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
    a, b = np.asarray(a, int), np.asarray(b, int)
    if len(a) == 0:
        return float("nan")
    po = float(np.mean(a == b))
    pi = 0.5 * (float(np.mean(a == 1)) + float(np.mean(b == 1)))
    pe = 2.0 * pi * (1.0 - pi)
    if abs(1.0 - pe) < 1e-12:
        return 1.0 if po == 1.0 else 0.0
    return float((po - pe) / (1.0 - pe))


def analyze_s1(raw_dir: Path, tables_dir: Path, cfg) -> dict[str, Any]:
    df = pd.read_csv(raw_dir / "exp_s1_memorisation_raw.csv")
    df["date_ts"] = pd.to_datetime(df["date"])
    n_tickers = cfg.data.n_assets
    n_years = pd.Timestamp(cfg.data.end).year - pd.Timestamp(cfg.data.start).year + 1  # 7 years (2018..2024)
    chance_map = {"ticker": 1.0 / n_tickers, "year": 1.0 / n_years}

    # 1. Primary summary table with Wilson CIs, exact binomial p, and Holm correction
    rows = []
    for (agent, provider, track), g in df.groupby(["agent", "provider", "track"], sort=True):
        valid = g[g["parse_ok"].astype(bool)]
        n_tot = int(len(g))
        n_val = int(len(valid))
        pr = n_val / n_tot if n_tot else np.nan
        for target, col in [("ticker", "ticker_correct"), ("year", "year_correct")]:
            k = int(valid[col].astype(bool).sum())
            acc, lo, hi = wilson(k, n_val, cfg.stats.alpha)
            ch = chance_map[target]
            p_val = float(binomtest(k, n_val, ch, alternative="greater").pvalue) if n_val else np.nan
            # Cluster-bootstrapped accuracy CI by date to account for same-date correlation
            if n_val and valid["date"].nunique() >= 5:
                _, cb_lo, cb_hi = cluster_bootstrap(
                    valid, "date", lambda d, c=col: float(d[c].astype(bool).mean()),
                    cfg.stats.n_boot, cfg.seed, cfg.stats.alpha,
                )
            else:
                cb_lo, cb_hi = lo, hi
            # Balanced accuracy across observed classes (guards against single-class collapse like predicting "2023")
            if target == "year" and n_val:
                true_y = valid["true_year"].astype(int)
                pred_y = pd.to_numeric(valid["pred_year"], errors="coerce")
                recalls = [float((pred_y[true_y == y] == y).mean()) for y in sorted(true_y.unique())]
                bal_acc = float(np.mean(recalls))
                top_pred = valid["pred_year"].value_counts(dropna=True)
                modal_pred_share = float(top_pred.iloc[0] / n_val) if len(top_pred) else np.nan
                modal_pred_val = str(int(top_pred.index[0])) if len(top_pred) else ""
            elif target == "ticker" and n_val:
                true_t = valid["true_asset"].astype(str)
                pred_t = valid["pred_ticker"].astype(str)
                recalls = [float((pred_t[true_t == t] == t).mean()) for t in sorted(true_t.unique())]
                bal_acc = float(np.mean(recalls))
                top_pred = pred_t.value_counts()
                modal_pred_share = float(top_pred.iloc[0] / n_val) if len(top_pred) else np.nan
                modal_pred_val = str(top_pred.index[0]) if len(top_pred) else ""
            else:
                bal_acc, modal_pred_share, modal_pred_val = np.nan, np.nan, ""

            rows.append({
                "agent": agent, "provider": provider, "track": track, "target": target,
                "k": k, "n_valid": n_val, "n_total": n_tot, "parse_rate": pr,
                "accuracy": acc, "wilson_lo": lo, "wilson_hi": hi,
                "cluster_lo": cb_lo, "cluster_hi": cb_hi,
                "chance": ch, "p_above_chance": p_val,
                "balanced_accuracy": bal_acc,
                "modal_pred": modal_pred_val, "modal_pred_share": modal_pred_share,
            })
    s1_tbl = pd.DataFrame(rows)
    s1_tbl["p_holm"] = holm(s1_tbl["p_above_chance"].to_numpy())
    s1_tbl["sig_holm_05"] = s1_tbl["p_holm"] < 0.05
    s1_tbl.to_csv(tables_dir / "exp_s1_memorisation_summary.csv", index=False)

    # 2. Causal pre-cutoff vs post-cutoff test for gpt-4o-mini (cutoff 2023-10-01)
    cutoff = pd.Timestamp("2023-10-01")
    cut_rows = []
    for agent in sorted(df["agent"].unique()):
        for track in ["controlled", "news"]:
            sub = df[(df["agent"] == agent) & (df["track"] == track) & (df["parse_ok"].astype(bool))]
            pre = sub[sub["date_ts"] < cutoff]
            post = sub[sub["date_ts"] >= cutoff]
            for target, col in [("ticker", "ticker_correct"), ("year", "year_correct")]:
                k_pre, n_pre = int(pre[col].sum()), int(len(pre))
                k_post, n_post = int(post[col].sum()), int(len(post))
                acc_pre = wilson(k_pre, n_pre) if n_pre else (np.nan, np.nan, np.nan)
                acc_post = wilson(k_post, n_post) if n_post else (np.nan, np.nan, np.nan)
                if n_pre and n_post:
                    _, p_fish = fisher_exact([[k_pre, n_pre - k_pre], [k_post, n_post - k_post]], alternative="two-sided")
                else:
                    p_fish = np.nan
                cut_rows.append({
                    "agent": agent, "track": track, "target": target,
                    "pre_k": k_pre, "pre_n": n_pre, "pre_acc": acc_pre[0], "pre_lo": acc_pre[1], "pre_hi": acc_pre[2],
                    "post_k": k_post, "post_n": n_post, "post_acc": acc_post[0], "post_lo": acc_post[1], "post_hi": acc_post[2],
                    "diff_pre_minus_post": acc_pre[0] - acc_post[0] if (n_pre and n_post) else np.nan,
                    "fisher_p_two_sided": float(p_fish),
                })
    cut_df = pd.DataFrame(cut_rows)
    cut_df.to_csv(tables_dir / "exp_s1_pre_post_cutoff.csv", index=False)

    # 3. Cross-model item-level agreement on news & controlled (memorisation vs shared residual cues)
    agree_rows = []
    models = sorted(df["agent"].unique())
    for track in ["controlled", "news"]:
        sub = df[df["track"] == track].copy()
        sub["item_key"] = sub["date"].astype(str) + "|" + sub["true_asset"].astype(str)
        for target, col in [("ticker", "ticker_correct"), ("year", "year_correct")]:
            piv = sub.pivot_table(index="item_key", columns="agent", values=col, aggfunc="first")
            for i in range(len(models)):
                for j in range(i + 1, len(models)):
                    m1, m2 = models[i], models[j]
                    pair = piv[[m1, m2]].dropna()
                    a, b = pair[m1].astype(int).to_numpy(), pair[m2].astype(int).to_numpy()
                    agree_rows.append({
                        "track": track, "target": target, "model_a": m1, "model_b": m2,
                        "n_items": int(len(pair)),
                        "both_correct": int(((a == 1) & (b == 1)).sum()),
                        "exact_agreement": float(np.mean(a == b)),
                        "cohen_kappa": cohen_kappa(a, b),
                        "gwet_ac1": gwet_ac1(a, b),
                    })
    agree_df = pd.DataFrame(agree_rows)
    agree_df.to_csv(tables_dir / "exp_s1_cross_model_agreement.csv", index=False)

    # 4. Headline-count stratification on news (tests residual linguistic cue density)
    hl_rows = []
    news_df = df[(df["track"] == "news") & (df["parse_ok"].astype(bool))].copy()
    news_df["hl_bin"] = pd.cut(news_df["n_headlines"], bins=[0, 1, 3, 100], labels=["1_hl", "2-3_hl", "4+_hl"])
    for (agent, hb), g in news_df.groupby(["agent", "hl_bin"], observed=True):
        n = int(len(g))
        tk = int(g["ticker_correct"].sum())
        yk = int(g["year_correct"].sum())
        t_ci = wilson(tk, n)
        y_ci = wilson(yk, n)
        hl_rows.append({
            "agent": agent, "headline_bin": str(hb), "n": n,
            "ticker_acc": t_ci[0], "ticker_lo": t_ci[1], "ticker_hi": t_ci[2],
            "year_acc": y_ci[0], "year_lo": y_ci[1], "year_hi": y_ci[2],
        })
    pd.DataFrame(hl_rows).to_csv(tables_dir / "exp_s1_news_headline_stratification.csv", index=False)

    return {
        "n_rows": int(len(df)),
        "models": models,
        "summary_rows": s1_tbl.to_dict(orient="records"),
    }


def _compute_judge_table(df: pd.DataFrame, judge_name: str, cfg) -> pd.DataFrame:
    rows = []
    for track, g_raw in df.groupby("track", sort=True):
        clean_raw = g_raw[g_raw["condition"] == "clean"]
        clean = clean_raw.dropna(subset=["score"])
        fams = [f for f in cfg.corruption.heldout if f in set(g_raw["condition"])]
        for fam in fams + ["heldout_pooled"]:
            conds = fams if fam == "heldout_pooled" else [fam]
            sub_raw = g_raw[g_raw["condition"].isin(conds)]
            sub = sub_raw.dropna(subset=["score"])
            n_tot = int(len(clean_raw) + len(sub_raw))
            n_val = int(len(clean) + len(sub))
            pr = n_val / n_tot if n_tot else np.nan
            both = pd.concat([clean.assign(_y=0), sub.assign(_y=1)])
            if len(clean) and len(sub):
                est, lo, hi = cluster_bootstrap(
                    both, "date", lambda d: auroc(d["score"], d["_y"]),
                    cfg.stats.n_boot, cfg.seed, cfg.stats.alpha,
                )
            else:
                est, lo, hi = np.nan, np.nan, np.nan
            rows.append({
                "judge": judge_name, "track": track, "family": fam,
                "n_corr_valid": int(len(sub)), "n_corr_total": int(len(sub_raw)),
                "n_clean_valid": int(len(clean)), "n_clean_total": int(len(clean_raw)),
                "parse_rate": pr,
                "auroc": est, "auroc_lo": lo, "auroc_hi": hi,
                "mean_score_clean": float(clean["score"].mean()) if len(clean) else np.nan,
                "mean_score_corr": float(sub["score"].mean()) if len(sub) else np.nan,
                "hist_cache_share": float((pd.concat([clean_raw, sub_raw])["source"] == "hist_cache").mean()),
            })
    return pd.DataFrame(rows)


def analyze_s2(raw_dir: Path, tables_dir: Path, cfg) -> dict[str, Any]:
    ds = pd.read_csv(raw_dir / "exp_s2_judge_deepseek_raw.csv")
    gm = pd.read_csv(raw_dir / "exp_s2_judge_gemini10d_raw.csv")

    ds_tbl = _compute_judge_table(ds, "deepseek-v4-flash", cfg)
    gm_tbl = _compute_judge_table(gm, "gemini-2.5-flash-lite (10d)", cfg)
    ds_tbl.to_csv(tables_dir / "exp_s2_judge_deepseek_30d.csv", index=False)
    gm_tbl.to_csv(tables_dir / "exp_s2_judge_gemini_10d.csv", index=False)

    # Paired date-clustered comparison on exact matched 10 dates (DeepSeek vs Gemini)
    m = gm.merge(
        ds[["track", "date", "asset", "condition", "score"]].rename(columns={"score": "score_ds"}),
        on=["track", "date", "asset", "condition"],
        how="inner",
    ).rename(columns={"score": "score_gm"})
    paired_rows = []
    for track, g in m.groupby("track", sort=True):
        clean = g[g["condition"] == "clean"].dropna(subset=["score_ds", "score_gm"])
        fams = [f for f in cfg.corruption.heldout if f in set(g["condition"])]
        for fam in fams + ["heldout_pooled"]:
            conds = fams if fam == "heldout_pooled" else [fam]
            sub = g[g["condition"].isin(conds)].dropna(subset=["score_ds", "score_gm"])
            both = pd.concat([clean.assign(_y=0), sub.assign(_y=1)])
            ds_ci = cluster_bootstrap(both, "date", lambda d: auroc(d["score_ds"], d["_y"]),
                                      cfg.stats.n_boot, cfg.seed, cfg.stats.alpha)
            gm_ci = cluster_bootstrap(both, "date", lambda d: auroc(d["score_gm"], d["_y"]),
                                      cfg.stats.n_boot, cfg.seed, cfg.stats.alpha)
            diff_ci = cluster_bootstrap(
                both, "date", lambda d: auroc(d["score_ds"], d["_y"]) - auroc(d["score_gm"], d["_y"]),
                cfg.stats.n_boot, cfg.seed, cfg.stats.alpha,
            )
            spear = float(both["score_ds"].corr(both["score_gm"], method="spearman"))
            paired_rows.append({
                "track": track, "family": fam, "n_dates": int(both["date"].nunique()),
                "n_paired_rows": int(len(both)),
                "ds_auroc": ds_ci[0], "ds_lo": ds_ci[1], "ds_hi": ds_ci[2],
                "gm_auroc": gm_ci[0], "gm_lo": gm_ci[1], "gm_hi": gm_ci[2],
                "diff_ds_minus_gm": diff_ci[0], "diff_lo": diff_ci[1], "diff_hi": diff_ci[2],
                "spearman_score_corr": spear,
            })
    paired_df = pd.DataFrame(paired_rows)
    paired_df.to_csv(tables_dir / "exp_s2_judge_deepseek_vs_gemini_matched10d.csv", index=False)

    # Head-to-head table vs CORA v1.0 corrected detectors (proposed_gbm, flags_only, confidence_only)
    det_path = ROOT / "results/final_v1_corrected/final/tables/detectors_primary.csv"
    if det_path.exists():
        det = pd.read_csv(det_path)
        comp = pd.concat([
            det[["track", "method", "family", "auroc", "auroc_lo", "auroc_hi"]],
            ds_tbl.assign(method="llm_judge_deepseek")[["track", "method", "family", "auroc", "auroc_lo", "auroc_hi"]],
            gm_tbl.assign(method="llm_judge_gemini_10d")[["track", "method", "family", "auroc", "auroc_lo", "auroc_hi"]],
        ], ignore_index=True)
        comp.to_csv(tables_dir / "exp_s2_detector_comparison_all_tracks.csv", index=False)

    return {
        "deepseek_total_rows": int(len(ds)),
        "deepseek_parse_rate": float(ds["parse_ok"].mean()),
        "gemini_total_rows": int(len(gm)),
        "gemini_parse_rate": float(gm["parse_ok"].mean()),
        "deepseek_pooled": ds_tbl[ds_tbl["family"] == "heldout_pooled"].to_dict(orient="records"),
        "gemini_pooled": gm_tbl[gm_tbl["family"] == "heldout_pooled"].to_dict(orient="records"),
    }


def analyze_s3(raw_dir: Path, tables_dir: Path, cfg) -> dict[str, Any]:
    s3 = pd.read_csv(raw_dir / "exp_s3_corruption_audit_deepseek_raw.csv")
    rows = []
    for (track, fam), g in s3.groupby(["track", "family"], sort=True):
        n_tot = int(len(g))
        valid = g[g["parse_ok"].astype(bool)]
        n_val = int(len(valid))
        fk = int(valid["fluent"].astype(int).sum())
        ak = int(valid["as_described"].astype(int).sum())
        f_ci = wilson(fk, n_val, cfg.stats.alpha)
        a_ci = wilson(ak, n_val, cfg.stats.alpha)
        rows.append({
            "track": track, "family": fam,
            "n_valid": n_val, "n_total": n_tot, "parse_rate": n_val / n_tot if n_tot else np.nan,
            "fluent_k": fk, "fluent": f_ci[0], "fluent_lo": f_ci[1], "fluent_hi": f_ci[2],
            "as_described_k": ak, "as_described": a_ci[0], "as_described_lo": a_ci[1], "as_described_hi": a_ci[2],
            "effective_rate_meta": float(g["effective_meta"].mean()),
            "hist_cache_hits": int((g["source"] == "hist_cache").sum()),
        })
    # Add pooled per-track and overall rows
    for track, g in s3.groupby("track", sort=True):
        valid = g[g["parse_ok"].astype(bool)]
        f_ci = wilson(int(valid["fluent"].sum()), len(valid), cfg.stats.alpha)
        a_ci = wilson(int(valid["as_described"].sum()), len(valid), cfg.stats.alpha)
        rows.append({
            "track": track, "family": "ALL_POOLED",
            "n_valid": int(len(valid)), "n_total": int(len(g)), "parse_rate": len(valid) / len(g),
            "fluent_k": int(valid["fluent"].sum()), "fluent": f_ci[0], "fluent_lo": f_ci[1], "fluent_hi": f_ci[2],
            "as_described_k": int(valid["as_described"].sum()),
            "as_described": a_ci[0], "as_described_lo": a_ci[1], "as_described_hi": a_ci[2],
            "effective_rate_meta": float(g["effective_meta"].mean()),
            "hist_cache_hits": int((g["source"] == "hist_cache").sum()),
        })
    valid_all = s3[s3["parse_ok"].astype(bool)]
    f_all = wilson(int(valid_all["fluent"].sum()), len(valid_all), cfg.stats.alpha)
    a_all = wilson(int(valid_all["as_described"].sum()), len(valid_all), cfg.stats.alpha)
    rows.append({
        "track": "ALL", "family": "ALL_POOLED",
        "n_valid": int(len(valid_all)), "n_total": int(len(s3)), "parse_rate": len(valid_all) / len(s3),
        "fluent_k": int(valid_all["fluent"].sum()), "fluent": f_all[0], "fluent_lo": f_all[1], "fluent_hi": f_all[2],
        "as_described_k": int(valid_all["as_described"].sum()),
        "as_described": a_all[0], "as_described_lo": a_all[1], "as_described_hi": a_all[2],
        "effective_rate_meta": float(s3["effective_meta"].mean()),
        "hist_cache_hits": int((s3["source"] == "hist_cache").sum()),
    })
    s3_tbl = pd.DataFrame(rows)
    s3_tbl.to_csv(tables_dir / "exp_s3_corruption_audit_2100.csv", index=False)

    # Inter-model agreement on exact 105-pair human audit overlap
    ov = pd.read_csv(raw_dir / "exp_s3_human_overlap_105_raw.csv")
    ov_ds = ov[ov["auditor"] == "deepseek-v4-flash"].set_index("blind_id")
    ov_gm = ov[ov["auditor"] == "gemini-2.5-flash-lite"].set_index("blind_id")
    ov_j = ov_ds.join(ov_gm, lsuffix="_ds", rsuffix="_gm")
    iaa = {}
    for col in ["fluent", "as_described"]:
        sub = ov_j.dropna(subset=[f"{col}_ds", f"{col}_gm"])
        a = sub[f"{col}_ds"].astype(int).to_numpy()
        b = sub[f"{col}_gm"].astype(int).to_numpy()
        iaa[col] = {
            "n_overlap": int(len(sub)),
            "deepseek_rate": float(a.mean()),
            "gemini_rate": float(b.mean()),
            "percent_agreement": float(np.mean(a == b)),
            "cohen_kappa": cohen_kappa(a, b),
            "gwet_ac1": gwet_ac1(a, b),
        }
    write_json(iaa, tables_dir / "exp_s3_human_overlap_inter_model_iaa.json")

    # Rich 4-criterion diagnostics (315 pairs, Gemini)
    rich = pd.read_csv(raw_dir / "exp_s3_rich_diagnostics_315_raw.csv")
    r_rows = []
    for (track, fam), g in rich.groupby(["track", "family"], sort=True):
        valid = g[g["parse_ok"].astype(bool)]
        n_v = int(len(valid))
        row: dict[str, Any] = {"track": track, "family": fam, "n_valid": n_v, "n_total": int(len(g)), "parse_rate": n_v / len(g)}
        for col in ["fluent", "as_described", "preserves_ground_truth", "free_of_obvious_artifacts"]:
            k = int(valid[col].astype(int).sum())
            est, lo, hi = wilson(k, n_v, cfg.stats.alpha)
            row[col] = est
            row[f"{col}_lo"] = lo
            row[f"{col}_hi"] = hi
        r_rows.append(row)
    # Overall rich summary
    vr = rich[rich["parse_ok"].astype(bool)]
    overall_r: dict[str, Any] = {
        "track": "ALL", "family": "ALL_POOLED",
        "n_valid": int(len(vr)), "n_total": int(len(rich)), "parse_rate": len(vr) / len(rich),
    }
    for col in ["fluent", "as_described", "preserves_ground_truth", "free_of_obvious_artifacts"]:
        est, lo, hi = wilson(int(vr[col].astype(int).sum()), len(vr), cfg.stats.alpha)
        overall_r[col] = est
        overall_r[f"{col}_lo"] = lo
        overall_r[f"{col}_hi"] = hi
    r_rows.append(overall_r)
    pd.DataFrame(r_rows).to_csv(tables_dir / "exp_s3_rich_diagnostics_315.csv", index=False)

    return {
        "n_audit_rows": int(len(s3)),
        "audit_parse_rate": float(s3["parse_ok"].mean()),
        "overall_fluent": f_all,
        "overall_as_described": a_all,
        "inter_model_105_iaa": iaa,
        "rich_315_overall": overall_r,
    }


def analyze_s4_offline_matched(tables_dir: Path, cfg) -> dict[str, Any]:
    """Exact matched-40d offline comparison: gpt-5.4-nano (none) vs gpt-5.4-nano-reasoning (low)."""
    p = pd.read_csv(ROOT / "results/final/predictions_seed0.csv.gz", parse_dates=["date"], low_memory=False)
    p = p[~p["condition"].str.contains("@")]
    none_df = p[(p["agent"] == "gpt-5.4-nano") & (p["split"] == "test")]
    low_df = p[(p["agent"] == "gpt-5.4-nano-reasoning") & (p["split"] == "test")]

    rows = []
    for track in ["controlled", "generic", "news"]:
        nd = none_df[none_df["track"] == track]
        ld = low_df[low_df["track"] == track]
        m = ld[["date", "asset", "condition", "prob", "label"]].merge(
            nd[["date", "asset", "condition", "prob"]],
            on=["date", "asset", "condition"],
            suffixes=("_low", "_none"),
        )
        for cond_grp, conds in [("clean", ["clean"]), ("heldout_pooled", list(cfg.corruption.heldout)),
                                *[(f, [f]) for f in cfg.corruption.heldout]]:
            sub = m[m["condition"].isin(conds)]
            if not len(sub):
                continue
            for metric_name, fn in [
                ("auroc", lambda d, c: auroc(np.asarray(d[c]), np.asarray(d["label"]))),
                ("ece", lambda d, c: cal.ece(np.asarray(d[c]), np.asarray(d["label"]))),
                ("brier", lambda d, c: cal.brier(np.asarray(d[c]), np.asarray(d["label"]))),
            ]:
                from cora.stats import cluster_bootstrap_multi

                none_ci, low_ci, diff_ci = cluster_bootstrap_multi(
                    sub, "date",
                    lambda d, f=fn: [f(d, "prob_none"), f(d, "prob_low"), f(d, "prob_low") - f(d, "prob_none")],
                    cfg.stats.n_boot, cfg.seed, cfg.stats.alpha,
                )
                rows.append({
                    "track": track, "condition": cond_grp, "metric": metric_name,
                    "n_dates": int(sub["date"].nunique()), "n_rows": int(len(sub)),
                    "none_est": none_ci[0], "none_lo": none_ci[1], "none_hi": none_ci[2],
                    "low_est": low_ci[0], "low_lo": low_ci[1], "low_hi": low_ci[2],
                    "diff_low_minus_none": diff_ci[0], "diff_lo": diff_ci[1], "diff_hi": diff_ci[2],
                })
    out_df = pd.DataFrame(rows)
    out_df.to_csv(tables_dir / "exp_s4_offline_matched40d_reasoning.csv", index=False)
    return {"n_comparisons": int(len(out_df))}


def main() -> int:
    out_dir = ROOT / "results/final_v1_supplementary"
    raw_dir = out_dir / "raw"
    tables_dir = out_dir / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    cfg = load_config(ROOT / "configs/final.yaml")

    summary = {
        "exp_s1": analyze_s1(raw_dir, tables_dir, cfg),
        "exp_s2": analyze_s2(raw_dir, tables_dir, cfg),
        "exp_s3": analyze_s3(raw_dir, tables_dir, cfg),
        "exp_s4_offline_matched": analyze_s4_offline_matched(tables_dir, cfg),
    }
    write_json(summary, out_dir / "supplementary_analysis_summary.json")
    print("Wrote all supplementary analysis tables to", tables_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
