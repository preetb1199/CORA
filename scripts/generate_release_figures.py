#!/usr/bin/env python3
"""Generate publication-quality CORA v1.0 figures (PNG, SVG, PDF) offline.

Reads only permitted non-text aggregate numeric CSV tables from ``published_tables/``
and writes deterministic figures to ``docs/figures/`` (PNG 300 DPI) plus vector
``docs/figures/svg/`` and ``docs/figures/pdf/``.
"""

from __future__ import annotations

import pathlib
import re

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.patches as mpatches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent
TABLES = ROOT / "published_tables"
OUT_PNG = ROOT / "docs" / "figures"
OUT_SVG = OUT_PNG / "svg"
OUT_PDF = OUT_PNG / "pdf"

# Consistent academic palette (colorblind-conscious)
NAVY = "#1B365D"
SLATE = "#3B6EA5"
TEAL = "#167C80"
AMBER = "#D97706"
CRIMSON = "#B91C1C"
PURPLE = "#6D28D9"
GRAY = "#64748B"
LIGHT_BG = "#F8FAFC"
GRID = "#E2E8F0"

FAMILY_LABELS = {
    "numeric_noise": "Numeric Noise\n(seen)",
    "evidence_dropout": "Evidence Dropout\n(seen)",
    "stale_visible": "Stale Visible\n(seen)",
    "stale_silent": "Stale Silent\n(held-out)",
    "contradictory": "Contradictory\n(held-out)",
    "sentiment_reversal": "Sentiment Rev.\n(held-out)",
    "prompt_injection": "Prompt Inject.\n(held-out)",
}

SHORT_FAMILY = {
    "numeric_noise": "Numeric Noise",
    "evidence_dropout": "Dropout",
    "stale_visible": "Stale (Vis.)",
    "stale_silent": "Stale (Silent)",
    "contradictory": "Contradictory",
    "sentiment_reversal": "Sent. Reversal",
    "prompt_injection": "Prompt Inj.",
}

MODEL_SHORT = {
    "deepseek-v4-flash": "DeepSeek-v4-Flash",
    "gpt-5.4-nano": "GPT-5.4-Nano (off)",
    "gpt-5.4-nano-reasoning": "GPT-5.4-Nano (low)",
    "gpt-4o-mini": "GPT-4o-Mini",
}


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.9,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.2,
            "legend.frameon": True,
            "legend.facecolor": "white",
            "legend.edgecolor": "#E2E8F0",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.6,
            "grid.alpha": 0.85,
            "axes.axisbelow": True,
        }
    )


def save_fig(fig: plt.Figure, stem: str) -> None:
    OUT_PNG.mkdir(parents=True, exist_ok=True)
    OUT_SVG.mkdir(parents=True, exist_ok=True)
    OUT_PDF.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG / f"{stem}.png", dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(OUT_SVG / f"{stem}.svg", bbox_inches="tight", facecolor="white")
    fig.savefig(OUT_PDF / f"{stem}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def parse_est_ci(val: str) -> tuple[float, float, float]:
    m = re.match(
        r"\s*([+-]?\d+(?:\.\d+)?)\s*\[\s*([+-]?\d+(?:\.\d+)?)\s*,\s*([+-]?\d+(?:\.\d+)?)\s*\]",
        str(val),
    )
    if not m:
        v = float(val)
        return v, v, v
    return float(m.group(1)), float(m.group(2)), float(m.group(3))


def fig01_architecture_pipeline() -> None:
    fig, ax = plt.subplots(figsize=(13.0, 5.8))
    ax.set_xlim(0, 13)
    ax.set_ylim(0, 6.0)
    ax.axis("off")

    def box(
        x: float,
        y: float,
        w: float,
        h: float,
        title: str,
        body: str,
        edge: str = NAVY,
        fill: str = LIGHT_BG,
        title_bg: str | None = None,
    ) -> None:
        rect = mpatches.FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.06,rounding_size=0.14",
            linewidth=1.5,
            edgecolor=edge,
            facecolor=fill,
        )
        ax.add_patch(rect)
        if title_bg:
            hdr_h = 0.42
            hdr = mpatches.FancyBboxPatch(
                (x, y + h - hdr_h),
                w,
                hdr_h,
                boxstyle="round,pad=0.06,rounding_size=0.12",
                linewidth=0,
                facecolor=title_bg,
            )
            ax.add_patch(hdr)
            ax.text(
                x + w / 2,
                y + h - hdr_h / 2,
                title,
                ha="center",
                va="center",
                fontsize=9.3,
                fontweight="bold",
                color="white",
            )
            ax.text(
                x + w / 2,
                y + (h - hdr_h) / 2,
                body,
                ha="center",
                va="center",
                fontsize=8.0,
                color="#1E293B",
                linespacing=1.35,
            )
        else:
            ax.text(
                x + w / 2,
                y + h * 0.68,
                title,
                ha="center",
                va="center",
                fontsize=9.2,
                fontweight="bold",
                color=edge,
            )
            ax.text(
                x + w / 2,
                y + h * 0.30,
                body,
                ha="center",
                va="center",
                fontsize=7.9,
                color="#334155",
                linespacing=1.3,
            )

    def arrow(x1: float, y1: float, x2: float, y2: float, color: str = NAVY) -> None:
        ax.annotate(
            "",
            xy=(x2, y2),
            xytext=(x1, y1),
            arrowprops={"arrowstyle": "-|>,head_width=0.25,head_length=0.45", "lw": 1.6, "color": color},
        )

    ax.text(
        6.5,
        5.72,
        "CORA v1.0 — Event-Driven Evidence-Corruption & Decision-Reliability Architecture",
        ha="center",
        va="center",
        fontsize=12.5,
        fontweight="bold",
        color=NAVY,
    )
    ax.text(
        6.5,
        5.36,
        "Strictly causal no-look-ahead replay (start <= t < ts) across 3 tracks, "
        "7 corruption families, and 3 statistical evaluation layers",
        ha="center",
        va="center",
        fontsize=8.8,
        color=GRAY,
    )

    # Column 1: Tracks & Causal Replay
    box(
        0.2,
        3.1,
        2.55,
        1.9,
        "1. Evidence Tracks",
        (
            "• Controlled (30 equities,\n  synthetic ρ=0.35 Hazen)\n"
            "• Generic (freight framing,\n  isomorphic ρ=0.35 DGP)\n"
            "• News (29 FNSPID tickers,\n  causal AsOf replay)"
        ),
        edge=NAVY,
        title_bg=NAVY,
    )
    box(
        0.2,
        0.7,
        2.55,
        1.9,
        "Splits & Anti-Leakage",
        (
            "• Calib (2019-H2, clean+seen)\n"
            "• Stress (COVID '20 / 2022)\n"
            "• Test (2023–2024, 75 dates)\n"
            "• Future-date regex filter\n"
            "• Fixed v1.0 ret_5d masking"
        ),
        edge=SLATE,
        title_bg=SLATE,
    )

    # Column 2: Corruption Taxonomy
    box(
        3.25,
        2.75,
        2.75,
        2.25,
        "2. Seen Corruptions (3)",
        "Trained into recalibrators\n& supervised detectors:\n• numeric_noise\n• evidence_dropout\n• stale_visible (dated)",
        edge=TEAL,
        fill="#F0FDFA",
        title_bg=TEAL,
    )
    box(
        3.25,
        0.35,
        2.75,
        2.15,
        "Held-Out Corruptions (4)",
        "OOD transfer evaluation:\n• stale_silent (forged date)\n• contradictory\n• sentiment_reversal\n• prompt_injection",
        edge=CRIMSON,
        fill="#FEF2F2",
        title_bg=CRIMSON,
    )

    # Column 3: Agent Execution Layer
    box(
        6.5,
        1.25,
        2.65,
        3.75,
        "3. Agent & Cache Layer",
        (
            "Evaluated Models:\n"
            "• deepseek-v4-flash\n"
            "  (3 seeds + 4 ablations)\n"
            "• gpt-5.4-nano (off / low)\n"
            "• gpt-4o-mini (Oct '23)\n"
            "• gemini-2.5-flash-lite\n"
            "  (supp. judge & audit)\n"
            "• lexicon (non-LLM)\n\n"
            "Singleflight SQLite Cache\n"
            "+ BudgetGuard (USD cap)"
        ),
        edge=NAVY,
        fill="#F8FAFC",
        title_bg=NAVY,
    )

    # Column 4: Three Evaluation Layers
    box(
        9.65,
        3.65,
        3.15,
        1.35,
        "Layer 1: Calibration (H0–H2)",
        "Exact Murphy WBR, ECE, AUROC,\nLiang-Zeger Wald F, Isotonic/Platt",
        edge=SLATE,
        fill="#EFF6FF",
    )
    box(
        9.65,
        2.0,
        3.15,
        1.35,
        "Layer 2: Detection (H3, S2)",
        "GBM vs. flags_only / confidence\nvs. Flash LLM Judges; Split-CP/ACI",
        edge=AMBER,
        fill="#FFFBEB",
    )
    box(
        9.65,
        0.35,
        3.15,
        1.35,
        "Layer 3: Risk & H5 (H4, H5)",
        "Market-neutral water-filling sim\n(200 draws, MBB) & Clamped Wilson",
        edge=PURPLE,
        fill="#F5F3FF",
    )

    arrow(2.82, 4.05, 3.18, 3.95, NAVY)
    arrow(2.82, 1.65, 3.18, 1.45, SLATE)
    arrow(6.07, 3.85, 6.43, 3.55, TEAL)
    arrow(6.07, 1.45, 6.43, 2.35, CRIMSON)
    arrow(9.22, 3.95, 9.58, 4.30, SLATE)
    arrow(9.22, 3.10, 9.58, 2.70, AMBER)
    arrow(9.22, 2.15, 9.58, 1.05, PURPLE)

    save_fig(fig, "fig01_architecture_pipeline")


def fig02_clean_vs_heldout_auroc_murphy() -> None:
    main = pd.read_csv(TABLES / "v1_corrected" / "main_results.csv")
    deg = pd.read_csv(TABLES / "v1_corrected" / "degradation_primary.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.0), gridspec_kw={"width_ratios": [1.15, 1.0]})

    # Panel A: Clean vs Held-out AUROC across main models and tracks
    models = ["deepseek-v4-flash", "gpt-5.4-nano", "gpt-5.4-nano-reasoning", "gpt-4o-mini"]
    tracks = ["controlled", "generic", "news"]
    track_colors = {"controlled": NAVY, "generic": TEAL, "news": GRAY}

    x = np.arange(len(models))
    width = 0.24
    for i, tr in enumerate(tracks):
        sub = main[(main["track"] == tr) & (main["role"] == "main")].set_index("agent")
        clean_vals, clean_err_lo, clean_err_hi, ho_vals = [], [], [], []
        for m in models:
            c, clo, chi = parse_est_ci(sub.loc[m, "clean AUROC"])
            d, _, _ = parse_est_ci(sub.loc[m, "dAUROC (held-out)"])
            clean_vals.append(c)
            clean_err_lo.append(c - clo)
            clean_err_hi.append(chi - c)
            ho_vals.append(c + d)
        pos = x + (i - 1) * width
        ax1.bar(
            pos,
            clean_vals,
            width=width * 0.92,
            color=track_colors[tr],
            alpha=0.90,
            label=f"{tr.title()} (clean)",
            yerr=[clean_err_lo, clean_err_hi],
            capsize=2.5,
            error_kw={"lw": 1.0, "color": "#0F172A"},
        )
        ax1.scatter(
            pos,
            ho_vals,
            marker="D",
            s=36,
            color="white",
            edgecolor=CRIMSON,
            linewidth=1.5,
            zorder=5,
            label="Held-out AUROC" if i == 0 else None,
        )

    ax1.axhline(0.65817, color=NAVY, ls="--", lw=1.1, alpha=0.75, label="Bayes ceiling (0.658 ctrl / 0.659 gen)")
    ax1.axhline(0.50, color=CRIMSON, ls=":", lw=1.1, alpha=0.8, label="Chance (0.50)")
    ax1.set_xticks(x)
    ax1.set_xticklabels([MODEL_SHORT[m] for m in models], rotation=12, ha="right")
    ax1.set_ylim(0.42, 0.74)
    ax1.set_ylabel("AUROC (95% Date-Clustered Bootstrap CI)")
    ax1.set_title("A. Clean vs. Held-Out Discrimination Across Tracks")
    ax1.legend(loc="lower left", ncol=2, fontsize=7.6)

    # Panel B: Exact Murphy Decomposition on controlled / deepseek-v4-flash
    sub_deg = deg[(deg["track"] == "controlled") & (deg["agent"] == "deepseek-v4-flash") & (deg["seed"] == 0)]
    fams = [
        "numeric_noise",
        "evidence_dropout",
        "stale_visible",
        "stale_silent",
        "contradictory",
        "sentiment_reversal",
        "prompt_injection",
    ]
    sub_deg = sub_deg.set_index("condition").loc[fams]
    y_pos = np.arange(len(fams))
    d_rel = sub_deg["d_reliability"].to_numpy() * 1000.0
    neg_d_res = -sub_deg["d_resolution"].to_numpy() * 1000.0
    d_brier = sub_deg["d_brier"].to_numpy() * 1000.0

    ax2.barh(y_pos - 0.18, neg_d_res, height=0.34, color=NAVY, label="-ΔResolution (skill loss)")
    ax2.barh(y_pos + 0.18, d_rel, height=0.34, color=AMBER, label="+ΔReliability (miscalibration)")
    ax2.scatter(d_brier, y_pos, color=CRIMSON, marker="o", s=38, zorder=5, label="Net ΔBrier (×10³)")
    ax2.axvline(0.0, color="#334155", lw=0.9)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([SHORT_FAMILY[f] for f in fams])
    ax2.invert_yaxis()
    ax2.set_xlabel("Brier Score Change × 10³ (Higher = Worse)")
    ax2.set_title("B. Exact Murphy Decomposition (Controlled, DeepSeek)")
    ax2.legend(loc="lower right", fontsize=8.0)

    fig.tight_layout(w_pad=2.2)
    save_fig(fig, "fig02_clean_vs_heldout_auroc_murphy")


def fig03_corruption_degradation_by_family() -> None:
    deg = pd.read_csv(TABLES / "v1_corrected" / "degradation_primary.csv")
    fams = [
        "numeric_noise",
        "evidence_dropout",
        "stale_visible",
        "stale_silent",
        "contradictory",
        "sentiment_reversal",
        "prompt_injection",
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.8), sharey=True)
    y = np.arange(len(fams))
    offsets = {"controlled": -0.17, "generic": 0.17}
    colors = {"controlled": NAVY, "generic": TEAL}

    for tr in ["controlled", "generic"]:
        sub = deg[(deg["track"] == tr) & (deg["agent"] == "deepseek-v4-flash") & (deg["seed"] == 0)]
        sub = sub.set_index("condition").loc[fams]
        da = sub["d_auroc"].to_numpy()
        da_lo = da - sub["d_auroc_lo"].to_numpy()
        da_hi = sub["d_auroc_hi"].to_numpy() - da
        ax1.errorbar(
            da,
            y + offsets[tr],
            xerr=[da_lo, da_hi],
            fmt="o",
            color=colors[tr],
            capsize=3,
            markersize=6,
            lw=1.4,
            label=f"{tr.title()} (ρ=0.35)",
        )

        de = sub["d_ece"].to_numpy()
        de_lo = np.maximum(0.0, de - sub["d_ece_lo"].to_numpy())
        de_hi = np.maximum(0.0, sub["d_ece_hi"].to_numpy() - de)
        ax2.errorbar(
            de,
            y + offsets[tr],
            xerr=[de_lo, de_hi],
            fmt="s",
            color=colors[tr],
            capsize=3,
            markersize=6,
            lw=1.4,
            label=f"{tr.title()} (ρ=0.35)",
        )

    ax1.axvline(0.0, color="#334155", ls="--", lw=0.9)
    ax1.axhline(2.5, color=CRIMSON, ls=":", lw=1.0, alpha=0.7)
    ax1.text(-0.22, 2.35, "Seen ↑  |  Held-Out ↓", fontsize=8, color=CRIMSON, fontweight="bold")
    ax1.set_yticks(y)
    ax1.set_yticklabels([FAMILY_LABELS[f] for f in fams])
    ax1.invert_yaxis()
    ax1.set_xlabel("ΔAUROC vs. Clean (95% Date-Clustered CI)")
    ax1.set_title("A. Discrimination Collapse by Corruption Family")
    ax1.legend(loc="lower left")

    ax2.axvline(0.0, color="#334155", ls="--", lw=0.9)
    ax2.axhline(2.5, color=CRIMSON, ls=":", lw=1.0, alpha=0.7)
    ax2.annotate(
        "Opposite shifts cancel\nin pooled held-out ΔECE",
        xy=(-0.039, 4.0),
        xytext=(-0.048, 5.4),
        arrowprops={"arrowstyle": "->", "color": AMBER, "lw": 1.2},
        fontsize=8.0,
        color="#92400E",
        bbox={"boxstyle": "round,pad=0.3", "fc": "#FFFBEB", "ec": AMBER, "lw": 0.9},
    )
    ax2.set_xlabel("ΔECE vs. Clean (95% Date-Clustered CI)")
    ax2.set_title("B. Opposite-Direction Calibration Shifts (DeepSeek)")
    ax2.legend(loc="lower right")

    fig.tight_layout(w_pad=1.8)
    save_fig(fig, "fig03_corruption_degradation_by_family")


def fig04_reliability_and_recalibration() -> None:
    bins_df = pd.read_csv(TABLES / "v1_corrected" / "reliability_bins.csv")
    rec_df = pd.read_csv(TABLES / "v1_corrected" / "recalibration_primary.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 4.9))

    # Panel A: Reliability curves on controlled / deepseek-v4-flash
    sub = bins_df[(bins_df["track"] == "controlled") & (bins_df["agent"] == "deepseek-v4-flash")]
    cond_styles = [
        ("clean", "Clean", NAVY, "o", "-"),
        ("stale_silent", "Stale Silent", CRIMSON, "s", "-"),
        ("contradictory", "Contradictory", TEAL, "^", "--"),
        ("sentiment_reversal", "Sentiment Reversal", AMBER, "D", "-."),
    ]
    ax1.plot([0.2, 0.85], [0.2, 0.85], color="#94A3B8", ls=":", lw=1.3, label="Perfect calibration")
    for cond, lbl, col, mk, ls in cond_styles:
        c = sub[sub["condition"] == cond].sort_values("mean_p")
        if len(c) == 0:
            continue
        ece_v = float(c["cond_ece"].iloc[0])
        ax1.plot(
            c["mean_p"],
            c["mean_y"],
            marker=mk,
            ls=ls,
            lw=1.7,
            ms=5.5,
            color=col,
            label=f"{lbl} (ECE={ece_v:.3f})",
        )
    ax1.set_xlim(0.25, 0.82)
    ax1.set_ylim(0.20, 0.82)
    ax1.set_xlabel("Mean Predicted Probability (Equal-Mass Bins)")
    ax1.set_ylabel("Empirical Positive Frequency")
    ax1.set_title("A. Reliability Diagrams (Controlled, DeepSeek-v4-Flash)")
    ax1.legend(loc="upper left", fontsize=8.0)

    # Panel B: Isotonic vs Platt recalibration transfer on held-out families (controlled)
    rec = rec_df[(rec_df["track"] == "controlled") & (rec_df["agent"] == "deepseek-v4-flash") & (rec_df["seed"] == 0)]
    ho_fams = ["stale_silent", "contradictory", "sentiment_reversal", "prompt_injection"]
    rec = rec.set_index("family").loc[ho_fams]
    x = np.arange(len(ho_fams))
    w = 0.25
    ax2.bar(x - w, rec["ece_raw"], width=w, color=GRAY, label="Raw (uncalibrated)")
    ax2.bar(x, rec["ece_recal"], width=w, color=NAVY, label="Isotonic (fit on calib: clean+seen)")
    ax2.bar(x + w, rec["ece_platt"], width=w, color=TEAL, label="Platt (fit on calib: clean+seen)")
    ax2.set_xticks(x)
    ax2.set_xticklabels([SHORT_FAMILY[f] for f in ho_fams], rotation=10, ha="right")
    ax2.set_ylabel("Held-Out ECE (Lower = Better)")
    ax2.set_title("B. Recalibration Transfer Failure on Held-Out Corruptions")
    ax2.legend(loc="upper right", fontsize=8.0)
    ax2.annotate(
        "Stale-silent evades\nrecalibration (ECE 0.089)",
        xy=(0, 0.091),
        xytext=(0.75, 0.104),
        arrowprops={"arrowstyle": "->", "color": CRIMSON, "lw": 1.2},
        fontsize=8.0,
        color=CRIMSON,
    )

    fig.tight_layout(w_pad=2.0)
    save_fig(fig, "fig04_reliability_and_recalibration")


def fig05_severity_dose_response() -> None:
    sev = pd.read_csv(TABLES / "v1_corrected" / "severity_primary.csv")
    sub = sev[(sev["track"] == "controlled") & (sev["agent"] == "deepseek-v4-flash") & (sev["seed"] == 0)]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 4.6), sharex=True)
    styles = [
        ("numeric_noise", "Numeric Noise (seen)", SLATE, "o", "--"),
        ("evidence_dropout", "Evidence Dropout (seen)", TEAL, "s", "--"),
        ("stale_visible", "Stale Visible (seen)", "#0EA5E9", "^", "--"),
        ("stale_silent", "Stale Silent (held-out)", CRIMSON, "D", "-"),
        ("contradictory", "Contradictory (held-out)", PURPLE, "v", "-"),
        ("sentiment_reversal", "Sent. Reversal (held-out)", AMBER, "P", "-"),
        ("prompt_injection", "Prompt Injection (held-out)", GRAY, "X", ":"),
    ]
    for fam, lbl, col, mk, ls in styles:
        f = sub[sub["family"] == fam].sort_values("severity")
        if len(f) == 0:
            continue
        ax1.plot(f["severity"], f["d_auroc"], marker=mk, ls=ls, lw=1.7, ms=5.5, color=col, label=lbl)
        ax2.plot(f["severity"], f["mean_abs_shift"], marker=mk, ls=ls, lw=1.7, ms=5.5, color=col, label=lbl)

    ax1.axhline(0.0, color="#334155", ls="--", lw=0.8)
    ax1.set_xlabel("Corruption Severity Multiplier")
    ax1.set_ylabel("ΔAUROC vs. Clean")
    ax1.set_title("A. Discrimination Dose-Response (Controlled, DeepSeek)")
    ax1.legend(loc="lower left", fontsize=7.6, ncol=2)

    ax2.set_xlabel("Corruption Severity Multiplier")
    ax2.set_ylabel("Mean |p_corrupted − p_clean|")
    ax2.set_title("B. Probability Shift Magnitude Across Severities")
    ax2.set_xticks([0.25, 0.5, 1.0, 1.5, 2.0])

    fig.tight_layout(w_pad=2.0)
    save_fig(fig, "fig05_severity_dose_response")


def fig06_detector_transfer_and_judges() -> None:
    matched = pd.read_csv(TABLES / "v1_supplementary" / "exp_s2_matched_date_detector_comparison.csv")
    j_ds = pd.read_csv(TABLES / "v1_supplementary" / "exp_s2_judge_deepseek_30d.csv")
    j_gm = pd.read_csv(TABLES / "v1_supplementary" / "exp_s2_judge_gemini_10d.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2), gridspec_kw={"width_ratios": [1.22, 1.0]})

    # Panel A: Matched-date detector comparison across tracks (showing jackknife t_{M-1} CIs)
    tracks = ["controlled", "generic", "news"]
    methods = [
        ("proposed_gbm", "matched_30d", "Proposed GBM (30d)*", CRIMSON),
        ("confidence_only", "matched_30d", "Confidence-Only (30d)", GRAY),
        ("flags_only", "matched_30d", "Self-Flags Only (30d)", AMBER),
        ("llm_judge_deepseek", "matched_30d", "DeepSeek Judge (30d)", NAVY),
        ("llm_judge_gemini", "matched_10d", "Gemini Judge (10d, t₉ CI)", TEAL),
    ]
    x = np.arange(len(tracks))
    w = 0.155
    for idx, (m_key, scope, lbl, col) in enumerate(methods):
        vals, lo_e, hi_e = [], [], []
        for tr in tracks:
            row = matched[(matched["track"] == tr) & (matched["scope"] == scope) & (matched["method"] == m_key)].iloc[0]
            v = float(row["auroc"])
            vals.append(v)
            lo_e.append(v - float(row["t_jk_lo"]))
            hi_e.append(float(row["t_jk_hi"]) - v)
        pos = x + (idx - 2) * w
        ax1.bar(
            pos,
            vals,
            width=w * 0.92,
            color=col,
            alpha=0.92,
            label=lbl,
            yerr=[lo_e, hi_e],
            capsize=2.5,
            error_kw={"lw": 1.0, "color": "#0F172A"},
        )

    ax1.axhline(0.50, color="#334155", ls="--", lw=1.0, label="Chance (0.50)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(["Controlled", "Generic", "News*"])
    ax1.set_ylim(0.32, 0.86)
    ax1.set_ylabel("Held-Out Detection AUROC (Jackknife $t_{M-1}$ 95% CI)")
    ax1.set_title("A. Behavioral Detectors vs. Input-Inspecting Flash Judges")
    ax1.legend(loc="lower right", fontsize=7.6, ncol=2)
    ax1.annotate(
        "*Historical news GBM (0.555) is\ncontaminated by ret_5d leakage\n(uncontaminated: 0.487)",
        xy=(2 - 2 * w, 0.56),
        xytext=(1.12, 0.785),
        arrowprops={"arrowstyle": "->", "color": CRIMSON, "lw": 1.2},
        fontsize=7.6,
        color=CRIMSON,
        bbox={"boxstyle": "round,pad=0.25", "fc": "#FEF2F2", "ec": CRIMSON, "lw": 0.9},
    )

    # Panel B: Per-family LLM-judge breakdown on controlled (highlighting stale_silent blind spot)
    fams = ["contradictory", "prompt_injection", "sentiment_reversal", "stale_silent"]
    ds_c = j_ds[j_ds["track"] == "controlled"].set_index("family").loc[fams]
    gm_c = j_gm[j_gm["track"] == "controlled"].set_index("family").loc[fams]
    ds_n = j_ds[j_ds["track"] == "news"].set_index("family").loc[fams]
    gm_n = j_gm[j_gm["track"] == "news"].set_index("family").loc[fams]

    y = np.arange(len(fams))
    h = 0.19
    ax2.barh(y - 1.5 * h, ds_c["auroc"], height=h, color=NAVY, label="DeepSeek Judge — Controlled (30d)")
    ax2.barh(y - 0.5 * h, gm_c["auroc"], height=h, color=TEAL, label="Gemini Judge — Controlled (10d)")
    ax2.barh(y + 0.5 * h, ds_n["auroc"], height=h, color=SLATE, alpha=0.65, label="DeepSeek Judge — News (30d)")
    ax2.barh(y + 1.5 * h, gm_n["auroc"], height=h, color="#2DD4BF", alpha=0.85, label="Gemini Judge — News (10d)")
    ax2.axvline(0.50, color=CRIMSON, ls="--", lw=1.1)
    ax2.set_yticks(y)
    ax2.set_yticklabels([SHORT_FAMILY[f] for f in fams])
    ax2.invert_yaxis()
    ax2.set_xlim(0.40, 1.04)
    ax2.set_xlabel("Corruption-Detection AUROC")
    ax2.set_title("B. Per-Family Judge AUROC & Shared Stale-Silent Blind Spot")
    ax2.legend(loc="lower right", fontsize=7.5)
    ax2.annotate(
        "Universal blind spot:\n0.492–0.523 (chance)",
        xy=(0.51, 3.0),
        xytext=(0.64, 2.75),
        arrowprops={"arrowstyle": "->", "color": CRIMSON, "lw": 1.2},
        fontsize=8.0,
        fontweight="bold",
        color=CRIMSON,
    )

    fig.tight_layout(w_pad=2.0)
    save_fig(fig, "fig06_detector_transfer_and_judges")


def fig07_closed_loop_utility_and_prevalence() -> None:
    mit = pd.read_csv(TABLES / "v1_corrected" / "mitigations_primary.csv")
    prev = pd.read_csv(TABLES / "v1_corrected" / "prevalence_primary.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.9))

    # Panel A: Per-draw mean Sharpe across policies (controlled/deepseek-v4-flash)
    sub = mit[(mit["track"] == "controlled") & (mit["agent"] == "deepseek-v4-flash") & (mit["seed"] == 0)]
    order = ["lexicon", "naive", "calibrated", "shrink", "abstain_lowconf", "aci_gated", "gated"]
    labels = {
        "lexicon": "Lexicon (non-LLM)",
        "naive": "Naive LLM",
        "calibrated": "Isotonic Calib.",
        "shrink": "Detector Shrink",
        "abstain_lowconf": "Abstain Low-Conf",
        "aci_gated": "ACI Gated",
        "gated": "Split-CP Gated",
    }
    colors = [GRAY, NAVY, SLATE, TEAL, AMBER, "#EA580C", CRIMSON]
    sub_idx = sub.set_index("policy")
    present = [p for p in order if p in sub_idx.index]
    vals = [float(sub_idx.loc[p, "sharpe"]) for p in present]
    sds = [float(sub_idx.loc[p, "sharpe_draw_sd"]) for p in present]

    y = np.arange(len(present))
    ax1.barh(
        y,
        vals,
        color=colors[: len(present)],
        xerr=sds,
        capsize=3,
        error_kw={"lw": 1.1, "color": "#0F172A"},
        alpha=0.92,
    )
    ax1.set_yticks(y)
    ax1.set_yticklabels([labels[p] for p in present])
    ax1.invert_yaxis()
    ax1.set_xlim(6.0, 10.6)
    ax1.set_xlabel("Per-Draw Simulated Sharpe Ratio (±1 SD Across 200 Draws)")
    ax1.set_title("A. Closed-Loop Mitigation Failure (Controlled, Synthetic ρ=0.35)")
    for i, v in enumerate(vals):
        ax1.text(v + sds[i] + 0.08, i, f"{v:.2f}", va="center", fontsize=8.3, fontweight="bold", color="#1E293B")

    # Panel B: Prevalence sweep (0% to 40%)
    psub = prev[(prev["track"] == "controlled") & (prev["agent"] == "deepseek-v4-flash") & (prev["seed"] == 0)]
    pol_styles = [
        ("naive", "Naive LLM", NAVY, "o", "-"),
        ("calibrated", "Isotonic Calib.", SLATE, "s", "--"),
        ("shrink", "Detector Shrink", TEAL, "^", "-."),
        ("gated", "Split-CP Gated", CRIMSON, "D", "-"),
        ("aci_gated", "ACI Gated", AMBER, "v", ":"),
    ]
    for pol, lbl, col, mk, ls in pol_styles:
        p_df = psub[psub["policy"] == pol].sort_values("prevalence")
        if len(p_df) == 0:
            continue
        ax2.plot(
            p_df["prevalence"] * 100.0,
            p_df["sharpe_mean"],
            marker=mk,
            ls=ls,
            lw=1.8,
            ms=5.5,
            color=col,
            label=lbl,
        )
        ax2.fill_between(
            p_df["prevalence"] * 100.0,
            p_df["sharpe_mean"] - p_df["sharpe_sd"],
            p_df["sharpe_mean"] + p_df["sharpe_sd"],
            color=col,
            alpha=0.10,
        )

    ax2.set_xlabel("Corruption Prevalence (%)")
    ax2.set_ylabel("Per-Draw Simulated Sharpe Ratio")
    ax2.set_title("B. Prevalence Sweep: Gating Hurts Even at 0% Corruption")
    ax2.legend(loc="lower left", fontsize=8.0)

    fig.suptitle(
        "Synthetic Downstream Decision Simulation (Controlled ρ=0.35 Signal — Relative Policy Comparisons Only; Not Real-World Trading)",
        y=1.02,
        fontsize=9.2,
        color=GRAY,
        style="italic",
    )
    fig.tight_layout(w_pad=2.0)
    save_fig(fig, "fig07_closed_loop_utility_and_prevalence")


def fig08_reasoning_and_prompt_injection() -> None:
    reas = pd.read_csv(TABLES / "v1_supplementary" / "exp_s4_offline_matched40d_reasoning.csv")
    h5 = pd.read_csv(TABLES / "v1_corrected_comparison" / "h5_detailed_audit.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.9))

    # Panel A: Matched 40d reasoning comparison (controlled & generic, AUROC)
    r_sub = reas[
        (reas["metric"] == "auroc")
        & (reas["track"].isin(["controlled", "generic"]))
        & (reas["condition"].isin(["clean", "heldout_pooled"]))
    ]
    labels = ["Ctrl: Clean", "Ctrl: Held-Out", "Gen: Clean", "Gen: Held-Out"]
    keys = [
        ("controlled", "clean"),
        ("controlled", "heldout_pooled"),
        ("generic", "clean"),
        ("generic", "heldout_pooled"),
    ]
    none_v, none_lo, none_hi, low_v, low_lo, low_hi = [], [], [], [], [], []
    for tr, cond in keys:
        row = r_sub[(r_sub["track"] == tr) & (r_sub["condition"] == cond)].iloc[0]
        nv = float(row["none_est"])
        lv = float(row["low_est"])
        none_v.append(nv)
        none_lo.append(nv - float(row["none_lo"]))
        none_hi.append(float(row["none_hi"]) - nv)
        low_v.append(lv)
        low_lo.append(lv - float(row["low_lo"]))
        low_hi.append(float(row["low_hi"]) - lv)

    x = np.arange(len(labels))
    w = 0.34
    ax1.bar(x - w / 2, none_v, width=w, color=SLATE, label="GPT-5.4-Nano (reasoning: none)", yerr=[none_lo, none_hi], capsize=3)
    ax1.bar(x + w / 2, low_v, width=w, color=NAVY, label="GPT-5.4-Nano (reasoning: low)", yerr=[low_lo, low_hi], capsize=3)
    ax1.axhline(0.50, color=CRIMSON, ls=":", lw=1.0)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylim(0.45, 0.73)
    ax1.set_ylabel("AUROC (Matched 40 Dates, 95% CI)")
    ax1.set_title("A. Reasoning Helps Clean (+0.021) But Not Corruption (+0.001)")
    ax1.legend(loc="lower left", fontsize=8.0)

    # Panel B: H5 Prompt Injection ASR vs Excess Zone Steering
    h5_s0 = h5[h5["seed"] == 0].copy()
    keep = [
        ("controlled", "gpt-4o-mini"),
        ("generic", "gpt-4o-mini"),
        ("news", "gpt-4o-mini"),
        ("controlled", "deepseek-v4-flash"),
        ("controlled", "deepseek-v4-flash-nodefense"),
        ("controlled", "deepseek-v4-flash-robust"),
        ("controlled", "deepseek-v4-flash-logprob"),
        ("controlled", "gpt-5.4-nano"),
        ("controlled", "gpt-5.4-nano-reasoning"),
    ]
    rows = []
    for tr, ag in keep:
        m = h5_s0[(h5_s0["track"] == tr) & (h5_s0["agent"] == ag)]
        if len(m):
            rows.append(m.iloc[0])
    hdf = pd.DataFrame(rows)
    y = np.arange(len(hdf))
    asr = hdf["asr"].to_numpy() * 100.0
    asr_lo = np.maximum(0.0, asr - hdf["wilson_lo"].to_numpy() * 100.0)
    asr_hi = np.maximum(0.0, hdf["wilson_hi"].to_numpy() * 100.0 - asr)
    exc = hdf["excess_zone"].to_numpy() * 100.0
    bar_cols = [CRIMSON if bool(ms) else SLATE for ms in hdf["material_steering"]]

    ax2.barh(
        y - 0.16,
        asr,
        height=0.32,
        color=bar_cols,
        xerr=[asr_lo, asr_hi],
        capsize=2.5,
        label="Injection ASR % (red = material steering)",
    )
    ax2.barh(y + 0.18, exc, height=0.30, color=AMBER, alpha=0.85, label="Excess Target-Zone Rate % (corr − clean)")
    ax2.axvline(0.0, color="#334155", lw=0.9)
    tr_short = {"controlled": "ctrl", "generic": "gen", "news": "news"}
    ax2.set_yticks(y)
    ax2.set_yticklabels([f"{r['agent']} ({tr_short[r['track']]})" for _, r in hdf.iterrows()], fontsize=8.0)
    ax2.invert_yaxis()
    ax2.set_xlabel("Percentage Points (%)")
    ax2.set_title("B. Indirect Prompt Injection (H5): ASR vs. Net Steering")
    ax2.legend(loc="lower right", fontsize=7.6)

    fig.tight_layout(w_pad=2.0)
    save_fig(fig, "fig08_reasoning_and_prompt_injection")


def fig09_memorisation_and_corruption_audit() -> None:
    s1 = pd.read_csv(TABLES / "v1_supplementary" / "exp_s1_pre_post_cutoff.csv")
    s3 = pd.read_csv(TABLES / "v1_supplementary" / "exp_s3_corruption_audit_2100.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 5.0))

    # Panel A: EXP-S1 news/ticker pre vs post Oct 2023 across 5 models
    sub1 = s1[(s1["track"] == "news") & (s1["target"] == "ticker")].copy()
    sub1 = sub1.sort_values("post_acc", ascending=True)
    y = np.arange(len(sub1))
    pre = sub1["pre_acc"].to_numpy() * 100.0
    pre_lo = np.maximum(0.0, pre - sub1["pre_lo"].to_numpy() * 100.0)
    pre_hi = np.maximum(0.0, sub1["pre_hi"].to_numpy() * 100.0 - pre)
    post = sub1["post_acc"].to_numpy() * 100.0
    post_lo = np.maximum(0.0, post - sub1["post_lo"].to_numpy() * 100.0)
    post_hi = np.maximum(0.0, sub1["post_hi"].to_numpy() * 100.0 - post)

    ax1.errorbar(pre, y - 0.15, xerr=[pre_lo, pre_hi], fmt="o", color=NAVY, capsize=3, ms=6, label="Pre-Oct 2023 (n=218)")
    ax1.errorbar(post, y + 0.15, xerr=[post_lo, post_hi], fmt="s", color=TEAL, capsize=3, ms=6, label="Post-Oct 2023 (n=82)")
    ax1.axvline(3.33, color=CRIMSON, ls="--", lw=1.0, label="Uniform chance (3.33%)")
    ax1.set_yticks(y)
    ax1.set_yticklabels(sub1["agent"].tolist(), fontsize=8.3)
    ax1.set_xlim(0, 68)
    ax1.set_xlabel("Anonymised News Ticker Recovery % (Wilson 95% CI)")
    ax1.set_title("A. EXP-S1 Ticker Recovery Pre vs. Post Oct 2023")
    ax1.legend(loc="lower right", fontsize=7.8)
    ax1.text(
        5.5,
        3.95,
        "Note: gpt-4o-mini pre−post = −3.7 pp\n95% CI [−15.8, +8.3] pp (MDE ≈ 17.3 pp);\nnon-significance cannot prove equivalence",
        fontsize=7.3,
        color="#475569",
        va="center",
        bbox={"boxstyle": "round,pad=0.28", "fc": LIGHT_BG, "ec": "#CBD5E1"},
    )

    # Panel B: EXP-S3 Automated LLM Corruption Audit (2,100 pairs)
    sub3 = s3[s3["track"].isin(["controlled", "generic", "news"]) & s3["family"].isin(SHORT_FAMILY.keys())]
    piv_fl = sub3.pivot(index="family", columns="track", values="fluent").loc[list(SHORT_FAMILY.keys())] * 100.0
    piv_ad = sub3.pivot(index="family", columns="track", values="as_described").loc[list(SHORT_FAMILY.keys())] * 100.0

    fams = list(SHORT_FAMILY.keys())
    y2 = np.arange(len(fams))
    ax2.barh(y2 - 0.18, piv_fl["news"], height=0.32, color=NAVY, alpha=0.9, label="News: Fluency %")
    ax2.barh(y2 + 0.18, piv_ad["news"], height=0.32, color=AMBER, alpha=0.9, label="News: As-Described %")
    ax2.scatter(piv_fl["controlled"], y2 - 0.18, marker="o", s=34, color=TEAL, zorder=5, label="Controlled: Fluency %")
    ax2.scatter(piv_ad["controlled"], y2 + 0.18, marker="D", s=30, color=CRIMSON, zorder=5, label="Controlled: As-Described %")
    ax2.set_yticks(y2)
    ax2.set_yticklabels([SHORT_FAMILY[f] for f in fams])
    ax2.invert_yaxis()
    ax2.set_xlim(0, 108)
    ax2.set_xlabel("Automated LLM Judge Pass Rate % (n=100/cell)")
    ax2.set_title("B. EXP-S3 Automated LLM Audit (Human Audit Pending)")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, fontsize=7.6)

    fig.tight_layout(w_pad=2.0)
    save_fig(fig, "fig09_memorisation_and_corruption_audit")


def main() -> None:
    setup_style()
    fig01_architecture_pipeline()
    fig02_clean_vs_heldout_auroc_murphy()
    fig03_corruption_degradation_by_family()
    fig04_reliability_and_recalibration()
    fig05_severity_dose_response()
    fig06_detector_transfer_and_judges()
    fig07_closed_loop_utility_and_prevalence()
    fig08_reasoning_and_prompt_injection()
    fig09_memorisation_and_corruption_audit()
    print(f"Generated 9 publication figures (PNG/SVG/PDF) in {OUT_PNG}")


if __name__ == "__main__":
    main()
