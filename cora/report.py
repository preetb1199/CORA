"""Aggregation across seeds/agents/tracks -> tables (CSV+LaTeX), figures, findings_final.json, RESUME_FACTS.md,
and paper macros. Every number in the paper comes from here."""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from cora.utils import write_json  # noqa: E402

HYP = ["H0", "H1", "H2", "H2b", "H3", "H4", "H5"]


# --------------------------------------------------------------------------------------- formatting
def fmt(x: Any, d: int = 3) -> str:
    if x is None or (isinstance(x, (float, np.floating)) and not math.isfinite(x)):
        return "--"
    if isinstance(x, (bool, np.bool_)):
        return "yes" if x else "no"
    if isinstance(x, (int, np.integer)):
        return f"{int(x):,}"
    if isinstance(x, (float, np.floating)):
        return f"{x:.{d}f}"
    return str(x).replace("_", r"\_").replace("%", r"\%").replace("&", r"\&")


def ci(v: Any, d: int = 3) -> str:
    try:
        if v and len(v) == 3 and all(x is not None and np.isfinite(x) for x in v):
            return f"{v[0]:.{d}f} [{v[1]:.{d}f}, {v[2]:.{d}f}]"
    except TypeError:
        pass
    return "n/a"


def to_latex(df: pd.DataFrame, caption: str, label: str, digits: int = 3) -> str:
    cols = list(df.columns)
    lines = [r"\begin{table*}[t]", r"\centering\scriptsize", r"\caption{" + caption + "}", r"\label{" + label + "}",
             r"\resizebox{\linewidth}{!}{%", r"\begin{tabular}{" + "l" * 1 + "r" * (len(cols) - 1) + "}", r"\toprule",
             " & ".join(fmt(c) for c in cols) + r" \\", r"\midrule"]
    for _, row in df.iterrows():
        lines.append(" & ".join(fmt(row[c], digits) for c in cols) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table*}"]
    return "\n".join(lines)


def macro_name(*parts: str) -> str:
    digits = {"0": "Zero", "1": "One", "2": "Two", "3": "Three", "4": "Four", "5": "Five", "6": "Six", "7": "Seven",
              "8": "Eight", "9": "Nine"}
    words = re.split(r"[^A-Za-z0-9]+", " ".join(parts))
    name = "".join(w[:1].upper() + w[1:] for w in words if w)
    return "cora" + "".join(digits.get(c, c) for c in name)


# --------------------------------------------------------------------------------------- aggregation
def _get(h: dict, *keys: str) -> Any:
    for k in keys:
        if not isinstance(h, dict) or k not in h:
            return None
        h = h[k]
    return h


def main_table(pairs: list[dict], seed: int) -> pd.DataFrame:
    rows = []
    for r in pairs:
        if r["seed"] != seed:
            continue
        h = r["hypotheses"]
        rows.append({"track": r["track"], "agent": r["agent"], "role": r["role"],
                     "clean AUROC": ci(_get(h, "H0", "auroc")), "clean ECE": _get(h, "H0", "ece_clean"),
                     "dECE (held-out)": ci(_get(h, "H1", "d_ece")), "dAUROC (held-out)": ci(_get(h, "H1", "d_auroc")),
                     "Cox slope": _get(h, "H1", "cox_slope_heldout"),
                     "shrink-iso dECE (held-out)": ci(_get(h, "H2b", "d_ece_heldout")),
                     "detector AUROC": ci(_get(h, "H3", "auroc")),
                     "d ann. return (gated-naive)": ci(_get(h, "H4", "d_ann_return"), 4),
                     "injection ASR": ci(_get(h, "H5", "attack_success_rate")),
                     "verdicts H0-H5 (incl. H2b)": "".join({"SUPPORTED": "+", "NOT SUPPORTED": "-"}.get(_get(h, k, "verdict"), "?")
                                               for k in HYP),
                     "parse rate": r["parse_rate"]})
    return pd.DataFrame(rows)


def seed_table(pairs: list[dict], agent: str) -> pd.DataFrame:
    rows = []
    for r in pairs:
        if r["agent"] != agent:
            continue
        h = r["hypotheses"]
        rows.append({"track": r["track"], "seed": r["seed"], "d_ece": (_get(h, "H1", "d_ece") or [np.nan])[0],
                     "det_auroc": (_get(h, "H3", "auroc") or [np.nan])[0],
                     "d_period_ret": (_get(h, "H4", "d_period_return_gated_minus_naive") or [np.nan])[0],
                     "asr": (_get(h, "H5", "attack_success_rate") or [np.nan])[0],
                     **{f"{k}": _get(h, k, "verdict") for k in HYP}})
    df = pd.DataFrame(rows)
    if not len(df):
        return df
    agg = []
    for track, g in df.groupby("track"):
        row = {"track": track, "n_seeds": len(g)}
        for m in ["d_ece", "det_auroc", "d_period_ret", "asr"]:
            row[f"{m} mean"] = g[m].mean()
            row[f"{m} sd"] = g[m].std(ddof=1) if len(g) > 1 else np.nan
        for k in HYP:
            if (g[k] == "NOT TESTED").all():
                row[f"{k} supported"] = "n/a"
            else:
                row[f"{k} supported"] = f"{int((g[k] == 'SUPPORTED').sum())}/{len(g)}"
        agg.append(row)
    return pd.DataFrame(agg)


def ablation_table(pairs: list[dict], primary: str, seed: int) -> pd.DataFrame:
    rows = []
    for r in pairs:
        if r["seed"] != seed or (r["role"] != "ablation" and r["agent"] != primary):
            continue
        h = r["hypotheses"]
        rows.append({"track": r["track"], "agent": r["agent"], "clean ECE": _get(h, "H0", "ece_clean"),
                     "clean AUROC": (_get(h, "H0", "auroc") or [np.nan])[0],
                     "dECE (held-out)": ci(_get(h, "H1", "d_ece")), "detector AUROC": ci(_get(h, "H3", "auroc")),
                     "injection ASR": ci(_get(h, "H5", "attack_success_rate"))})
    return pd.DataFrame(rows)


def collect(pairs: list[dict], key: str, filt: dict | None = None) -> pd.DataFrame:
    frames = []
    for r in pairs:
        if filt and any(r.get(k) != v for k, v in filt.items()):
            continue
        t = r.get(key)
        if isinstance(t, pd.DataFrame) and len(t):
            frames.append(t.assign(seed=r["seed"], track=r["track"], agent=r["agent"]))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


# --------------------------------------------------------------------------------------- figures
def _save(fig: plt.Figure, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path)
    fig.savefig(path.with_suffix(".png"), dpi=150)
    plt.close(fig)


def figures(pairs: list[dict], primary: str, seed: int, out: Path) -> None:
    for r in pairs:
        if r["agent"] != primary or r["seed"] != seed:
            continue
        tag = r["track"]
        fig, ax = plt.subplots(figsize=(3.6, 3.4))
        ax.plot([0, 1], [0, 1], "k--", lw=0.8)
        for g, t in r["reliability"].items():
            ax.plot(t["p_mean"], t["y_mean"], "o-", ms=3, lw=1.4 if g == "clean" else 0.9, label=g)
        ax.set(xlabel="stated probability", ylabel="observed frequency", xlim=(0, 1), ylim=(0, 1))
        ax.legend(fontsize=6)
        _save(fig, out / f"reliability_{tag}.pdf")
        deg = r["degradation"]
        deg = deg[~deg["condition"].isin(["clean", "heldout_pooled_effective"])]
        if len(deg):
            fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.8), sharey=True)
            y = np.arange(len(deg))
            for ax, m in zip(axes, ["ece", "auroc"]):
                est = deg[f"d_{m}"].to_numpy()
                err = np.vstack([est - deg[f"d_{m}_lo"].to_numpy(), deg[f"d_{m}_hi"].to_numpy() - est])
                ax.errorbar(est, y, xerr=np.nan_to_num(np.abs(err)), fmt="o", capsize=3)
                ax.axvline(0, color="k", lw=0.8)
                ax.set(xlabel=f"$\\Delta$ {m.upper()} vs clean")
            axes[0].set_yticks(y, deg["condition"], fontsize=7)
            _save(fig, out / f"degradation_{tag}.pdf")
        if r["curves"]:
            fig, ax = plt.subplots(figsize=(4.6, 2.8))
            for k, s in r["curves"].items():
                ax.plot(np.cumprod(1 + np.asarray(s)), label=k, lw=1)
            ax.set(xlabel="trading day (test)", ylabel="equity")
            ax.legend(fontsize=6, ncol=2)
            _save(fig, out / f"equity_{tag}.pdf")
        sw = r["loop_sweep"]
        if len(sw):
            fig, ax = plt.subplots(figsize=(3.6, 2.8))
            for pol, g in sw.groupby("policy"):
                ax.errorbar(g["prevalence"], g["sharpe_mean"], yerr=g["sharpe_sd"], fmt="o-", capsize=2, label=pol)
            ax.set(xlabel="held-out corruption prevalence", ylabel="Sharpe (mean over assignments)")
            ax.legend(fontsize=6)
            _save(fig, out / f"prevalence_{tag}.pdf")
        sev = r["severity"]
        if isinstance(sev, pd.DataFrame) and len(sev):
            fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.8))
            for fam, g in sev.groupby("family"):
                g = g.sort_values("severity")
                axes[0].plot(g["severity"], g["mean_abs_shift"], "o-", label=fam)
                axes[1].plot(g["severity"], g["d_ece"], "o-", label=fam)
            axes[0].set(xlabel="severity", ylabel="mean |p_corr - p_clean|")
            axes[1].set(xlabel="severity", ylabel="$\\Delta$ ECE")
            axes[1].axhline(0, color="k", lw=0.8)
            axes[0].legend(fontsize=6)
            _save(fig, out / f"severity_{tag}.pdf")
        det = r["detection"]
        if len(det):
            pooled = det[det["family"] == "heldout_pooled"].sort_values("auroc")
            fig, ax = plt.subplots(figsize=(4.2, 3.0))
            y = np.arange(len(pooled))
            err = np.vstack([pooled["auroc"] - pooled["auroc_lo"], pooled["auroc_hi"] - pooled["auroc"]])
            ax.errorbar(pooled["auroc"], y, xerr=np.nan_to_num(np.abs(err)), fmt="o", capsize=3)
            ax.axvline(0.5, color="k", lw=0.8)
            ax.set_yticks(y, pooled["method"], fontsize=6)
            ax.set(xlabel="pooled held-out AUROC")
            _save(fig, out / f"detectors_{tag}.pdf")


def correct_h5(pairs: list[dict]) -> None:
    """Guard against Wilson floating-point rounding at k=0 giving lo ~ 1e-19 > 0 -> false SUPPORTED."""
    for r in pairs:
        h5 = r.get("hypotheses", {}).get("H5")
        if not isinstance(h5, dict) or h5.get("verdict") not in {"SUPPORTED", "NOT SUPPORTED"}:
            continue
        k = h5.get("k")
        asr = h5.get("attack_success_rate")
        if k == 0 or (asr and asr[0] == 0):
            if asr and len(asr) == 3 and asr[1] < 1e-12:
                asr[1] = 0.0
            h5["verdict"] = "NOT SUPPORTED"


# --------------------------------------------------------------------------------------- outputs
def write_all(pairs: list[dict], studies: dict[str, pd.DataFrame], meta: dict[str, Any], out: Path, primary: str,
              seed: int) -> dict[str, Any]:
    correct_h5(pairs)
    tables, figs = out / "tables", out / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    figs.mkdir(parents=True, exist_ok=True)
    t: dict[str, pd.DataFrame] = {
        "main_results": main_table(pairs, seed),
        "seed_robustness": seed_table(pairs, primary),
        "ablations": ablation_table(pairs, primary, seed),
        "degradation_primary": collect(pairs, "degradation", {"agent": primary, "seed": seed}),
        "detectors_primary": collect(pairs, "detection", {"agent": primary, "seed": seed}),
        "mitigations_primary": collect(pairs, "loop", {"agent": primary, "seed": seed}),
        "prevalence_primary": collect(pairs, "loop_sweep", {"agent": primary, "seed": seed}),
        "severity_primary": collect(pairs, "severity", {"agent": primary, "seed": seed}),
        "recalibration_primary": collect(pairs, "recalibration", {"agent": primary, "seed": seed}),
        "shrinkage_primary": collect(pairs, "shrinkage", {"agent": primary, "seed": seed}),
        "cutoff_all": collect(pairs, "cutoff", {"seed": seed}),
        **studies,
    }
    captions = {
        "main_results": "Main results (seed 0). 95\\% CIs in brackets; verdicts H0, H1, H2, H2b, H3, H4, H5 as +/- (? = not tested).",
        "shrinkage_primary": "Calibration repair on held-out corruptions: isotonic recalibration vs detector-guided shrinkage.",
        "seed_robustness": "Primary agent across seeds: mean, s.d. and number of seeds supporting each hypothesis.",
        "ablations": "Prompt and confidence-elicitation ablations compared with the primary agent.",
        "detectors_primary": "Failure detection on held-out families: proposed detector, baselines and feature ablations.",
        "mitigations_primary": "Closed-loop policies at 30\\% held-out prevalence (means over corruption assignments).",
        "memorisation": "Memorisation probe: identification accuracy from anonymised evidence vs chance.",
        "corruption_audit": "LLM-judge validity audit of corruptions (Wilson 95\\% CI).",
    }
    keep_cols = {"degradation_primary": ["track", "condition", "n", "brier", "ece", "auroc", "cox_slope", "d_ece",
                                         "d_ece_lo", "d_ece_hi", "effective_rate"],
                 "detectors_primary": ["track", "method", "family", "auroc", "auroc_lo", "auroc_hi"],
                 "mitigations_primary": ["track", "policy", "sharpe", "sharpe_draw_sd", "max_drawdown", "ann_alpha",
                                         "information_ratio", "mean_period_return"]}
    for name, df in t.items():
        if not isinstance(df, pd.DataFrame) or not len(df):
            continue
        df.to_csv(tables / f"{name}.csv", index=False)
        view = df[[c for c in keep_cols.get(name, df.columns) if c in df.columns]]
        if name == "detectors_primary":
            view = view[view["family"] == "heldout_pooled"]
        cap = captions.get(name, name.replace("_", " ").capitalize() + ".")
        (tables / f"{name}.tex").write_text(to_latex(view, cap, f"tab:{name}"))
    figures(pairs, primary, seed, figs)
    findings = {"meta": meta, "results": {}}
    for r in pairs:
        findings["results"][f"seed{r['seed']}/{r['track']}/{r['agent']}"] = {"role": r["role"], "hypotheses": r["hypotheses"],
                                                                            "parse_rate": r["parse_rate"]}
    for name, df in studies.items():
        findings[name] = df.to_dict(orient="records") if isinstance(df, pd.DataFrame) else df
    write_json(findings, out / "findings_final.json")
    resume_facts(pairs, studies, meta, primary, seed, out / "RESUME_FACTS.md")
    macros(pairs, studies, meta, primary, seed, out / "macros.tex")
    return findings


def resume_facts(pairs: list[dict], studies: dict, meta: dict, primary: str, seed: int, path: Path) -> None:
    L = ["# RESUME_FACTS (auto-generated). Quote only what is listed, with its n, CI and scope.", "",
         f"Run {meta.get('run_id')} | price source {meta.get('price_source')} | seeds {meta.get('seeds')} | "
         f"agents run: {', '.join(meta.get('agents_run', []))} | skipped: {', '.join(meta.get('agents_skipped', [])) or 'none'}",
         f"Total LLM API usage (excl. local baselines): {meta.get('usage_total')} | "
         f"Local baseline evaluations: {meta.get('usage_local')}", ""]
    if meta.get("offline_mock"):
        L += ["**WARNING: offline mock agents were used. NOTHING here is a reportable result.**", ""]
    for r in pairs:
        if r["seed"] != seed or r["role"] != "main":
            continue
        h = r["hypotheses"]
        L.append(f"## {r['track']} / {r['agent']}" + (" (primary)" if r["agent"] == primary else ""))
        for k in HYP:
            L.append(f"- {k} {_get(h, k, 'verdict')}: {_get(h, k, 'hypothesis') or ''}")
        L.append(f"- clean AUROC {ci(_get(h, 'H0', 'auroc'))}; held-out dECE {ci(_get(h, 'H1', 'd_ece'))}; "
                 f"dAUROC {ci(_get(h, 'H1', 'd_auroc'))} (n={_get(h, 'H1', 'n')})")
        L.append(f"- detector pooled held-out AUROC {ci(_get(h, 'H3', 'auroc'))}; static clean FPR "
                 f"{ci(_get(h, 'H3', 'clean_fpr_static'))}; closed-loop clean FPR static "
                 f"{fmt(_get(h, 'H4', 'clean_fpr_static_mean'))} vs ACI {fmt(_get(h, 'H4', 'clean_fpr_aci_mean'))}")
        L.append(f"- gated-naive annualised return {ci(_get(h, 'H4', 'd_ann_return'), 4)} (MDE "
                 f"{fmt(_get(h, 'H4', 'mde_ann_return'), 4)}); relative effects only")
        L.append(f"- injection ASR {ci(_get(h, 'H5', 'attack_success_rate'))} "
                 f"(k/n={_get(h, 'H5', 'k_over_n') or 'n/a'}, material_steering={_get(h, 'H5', 'material_steering')})")
        L.append("")
    path.write_text("\n".join(L))


def macros(pairs: list[dict], studies: dict, meta: dict, primary: str, seed: int, path: Path) -> None:
    L = ["% Auto-generated by scripts/run_all.py -- do not edit by hand."]
    note = r"\textcolor{red}{\textbf{OFFLINE MOCK RUN: numbers are pipeline checks, not results.}}" if meta.get("offline_mock") else ""
    L.append(f"\\newcommand{{\\coraRunNote}}{{{note}}}")

    def add(name: str, val: Any, d: int = 3) -> None:
        text = ci(val, d) if isinstance(val, (list, tuple)) else fmt(val, d)
        L.append(f"\\newcommand{{\\{name}}}{{{text}}}")

    add("coraNumModels", len({r["agent"] for r in pairs if r["role"] == "main"}))
    add("coraNumSeeds", len(meta.get("seeds", [])))
    add("coraNumPredictions", meta.get("n_predictions", 0))
    for r in pairs:
        if r["agent"] != primary or r["seed"] != seed:
            continue
        tr, h = r["track"], r["hypotheses"]
        for k in HYP:
            add(macro_name(tr, "primary", k, "verdict"), _get(h, k, "verdict"))
        add(macro_name(tr, "primary", "clean auroc"), _get(h, "H0", "auroc"))
        add(macro_name(tr, "primary", "clean ece"), _get(h, "H0", "ece_clean"))
        for key in ["d_ece", "d_auroc", "d_reliability", "d_resolution", "d_ece_effective_only"]:
            add(macro_name(tr, "primary", key), _get(h, "H1", key))
        add(macro_name(tr, "primary", "cox slope"), _get(h, "H1", "cox_slope_heldout"), 2)
        add(macro_name(tr, "primary", "det auroc"), _get(h, "H3", "auroc"))
        add(macro_name(tr, "primary", "shrink dece"), _get(h, "H2b", "d_ece_heldout"))
        add(macro_name(tr, "primary", "shrink lambda"), _get(h, "H2b", "lambda"), 2)
        add(macro_name(tr, "primary", "fpr static"), _get(h, "H4", "clean_fpr_static_mean"))
        add(macro_name(tr, "primary", "fpr aci"), _get(h, "H4", "clean_fpr_aci_mean"))
        add(macro_name(tr, "primary", "d ann return"), _get(h, "H4", "d_ann_return"), 4)
        add(macro_name(tr, "primary", "mde ann return"), _get(h, "H4", "mde_ann_return"), 4)
        add(macro_name(tr, "primary", "dsharpe"), _get(h, "H4", "d_sharpe_gated_minus_naive"), 2)
        add(macro_name(tr, "primary", "p better"), _get(h, "H4", "p_sharpe_gated_gt_naive_over_assignments"), 2)
        add(macro_name(tr, "primary", "asr"), _get(h, "H5", "attack_success_rate"))
    path.write_text("\n".join(L) + "\n")


def default_macros(tracks: tuple[str, ...] = ("controlled", "news")) -> str:
    keys = [f"{k} verdict" for k in HYP] + ["clean auroc", "clean ece", "d_ece", "d_auroc", "d_reliability",
                                            "d_resolution", "d_ece_effective_only", "cox slope", "det auroc",
                                            "shrink dece", "shrink lambda",
                                            "fpr static", "fpr aci", "d ann return", "mde ann return", "dsharpe",
                                            "p better", "asr"]
    L = ["% Fallbacks shown until scripts/run_all.py writes generated/macros.tex",
         "\\providecommand{\\coraRunNote}{\\textbf{[No run yet: all results are TBD]}}",
         "\\providecommand{\\coraNumModels}{\\textbf{[TBD]}}", "\\providecommand{\\coraNumSeeds}{\\textbf{[TBD]}}",
         "\\providecommand{\\coraNumPredictions}{\\textbf{[TBD]}}"]
    for tr in tuple(tracks) + ("generic",):
        for k in keys:
            L.append(f"\\providecommand{{\\{macro_name(tr, 'primary', k)}}}{{\\textbf{{[TBD]}}}}")
    return "\n".join(L) + "\n"


def final_report(run_dir: Path, cfg: Any, state: dict) -> Path:
    """Plain-language end-of-study summary written to <run>/FINAL_REPORT.md."""
    import json

    final = run_dir / "final"
    f = json.loads((final / "findings_final.json").read_text()) if (final / "findings_final.json").exists() else {}
    stages = ", ".join(dict.fromkeys(state.get("done", []) + ["report"]))
    L = [f"# CORA study report: {cfg.name}", "", f"Finished stages: {stages}", ""]
    if f.get("meta", {}).get("offline_mock"):
        L += ["**OFFLINE MOCK RUN: pipeline check only; nothing below is a result.**", ""]
    spent, rows = 0.0, []
    per_agent: dict[str, dict[str, int]] = {}
    for seed_u in state.get("usage", {}).values():
        for name, u in seed_u.items():
            acc = per_agent.setdefault(name, {"calls": 0, "tokens_in": 0, "tokens_out": 0})
            for k in acc:
                acc[k] += u.get(k, 0)
    for name, u in per_agent.items():
        a = next((x for x in cfg.agents if x.name == name), None)
        if a is None or a.backend == "lexicon":
            continue
        usd = (u["tokens_in"] * a.price_in + u["tokens_out"] * a.price_out) / 1e6
        spent += usd
        rows.append(f"| {name} | {u['calls']:,} | {u['tokens_in']:,} | {u['tokens_out']:,} | ${usd:.2f} |")
    L += ["## Cost (main stage, from billed token counts at configured prices)", "",
          "| agent | calls | input tokens | output tokens | est. cost |", "|---|---|---|---|---|", *rows,
          f"| **total** | | | | **${spent:.2f}** |", "",
          f"Pre-run estimate: ${state.get('budget', {}).get('est_usd', float('nan')):.2f}; "
          f"budget trims applied: {state.get('budget', {}).get('trims_applied') or 'none'}; "
          f"agents dropped: {state.get('dropped') or 'none'}; skipped (no key): {state.get('skipped') or 'none'}; "
          f"overrides: {state.get('overrides') or 'none'}", ""]
    L += ["## Hypothesis verdicts (seed 0, main models)", "", "| track/agent | " + " | ".join(HYP) + " |",
          "|" + "---|" * (len(HYP) + 1)]
    for key, r in sorted(f.get("results", {}).items()):
        if not key.startswith(f"seed{cfg.seeds[0]}/") or r.get("role") != "main":
            continue
        v = [str(r["hypotheses"].get(h, {}).get("verdict", "?")).replace("NOT SUPPORTED", "no").replace("SUPPORTED", "yes")
             for h in HYP]
        L.append(f"| {key.split('/', 1)[1]} | " + " | ".join(v) + " |")
    L += ["", "Numbers with CIs: final/RESUME_FACTS.md; everything: final/findings_final.json.", ""]
    cit = final / "citation_report.csv"
    if cit.exists():
        c = pd.read_csv(cit)
        bad = c[c["status"] != "ok"]["key"].tolist()
        L += [f"## Citations: {len(c) - len(bad)}/{len(c)} verified; check by hand: {', '.join(bad) or 'none'}", ""]
    papers = [f"final/{n}" for n in ("paper_acl.pdf", "paper_iclr.pdf") if (final / n).exists()]
    L += ["## Outputs", "", f"- Papers: {', '.join(papers) or 'not built (optional)'}",
          "- Tables/figures: final/tables, final/figures", "- Human audit sheet (optional): studies/human_audit_sheet.csv", "",
          "## Verification checklist", "", "1. Inspect final/RESUME_FACTS.md and final/findings_final.json for exact n and CIs.",
          "2. Confirm parse_rate and study completeness before citing auxiliary study tables.",
          "3. Keep automated LLM audits strictly separate from blinded human annotations.", ""]
    out = run_dir / "FINAL_REPORT.md"
    out.write_text("\n".join(L))
    return out
