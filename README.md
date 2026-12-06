# CORA — Calibration, Failure Detection, and Closed-Loop Risk Under Input Corruption

<p align="center">
  <strong>How realistic input corruptions propagate through event-driven LLM probability-forecasting and decision pipelines.</strong>
</p>

<p align="center">
  <a href="https://github.com/preetb1199/CORA/actions/workflows/ci.yml"><img src="https://github.com/preetb1199/CORA/actions/workflows/ci.yml/badge.svg" alt="CI Status"></a>
  <a href="https://www.python.org/downloads/"><img src="https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-3776AB.svg" alt="Python 3.10 | 3.11 | 3.12"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-167C80.svg" alt="MIT License"></a>
  <a href="https://github.com/preetb1199/CORA/releases/tag/v1.0.0"><img src="https://img.shields.io/badge/release-v1.0.0-1B365D.svg" alt="Release v1.0.0"></a>
  <a href="https://preetb1199.github.io/CORA/"><img src="https://img.shields.io/badge/project%20page-GitHub%20Pages-3B6EA5.svg" alt="Project Webpage"></a>
</p>

<p align="center">
  <a href="#abstract">Abstract</a> &middot;
  <a href="#executive-summary-of-verified-findings">Key Findings</a> &middot;
  <a href="#architecture--experimental-pipeline">Architecture</a> &middot;
  <a href="#verified-results--figures">Results &amp; Figures</a> &middot;
  <a href="#quick-start-100-offline-0-api-cost">Quick Start</a> &middot;
  <a href="#scientific-limitations--audit-disclosures">Limitations</a> &middot;
  <a href="#citation">Citation</a>
</p>

> **Release Scope:** **CORA v1.0.0** is a frozen, independently audited open-source research baseline and reproducible benchmark harness (**not** an accepted ACL, ICML, NeurIPS, or ICLR conference paper). All numerical claims below are audited directly against raw historical artifacts (`588,458` main LLM calls + `259,380` local lexicon evaluations) and supplementary validation studies (`11,887` fresh calls + `8,188` historical cache hits).

---

## Abstract

Deployed LLM decision systems rarely operate on clean, verified inputs—they ingest noisy feeds, missing fields, stale records, contradictory updates, inverted sentiment, and untrusted text carrying indirect prompt injections. **CORA** is a strictly causal, event-driven evaluation harness that injects **3 seen** (`numeric_noise`, `evidence_dropout`, `stale_visible`) and **4 held-out** (`stale_silent`, `contradictory`, `sentiment_reversal`, `prompt_injection`) corruption families into LLM probability-forecasting pipelines and traces failure propagation end-to-end across three layers:

1. **Probabilistic Calibration & Discrimination (`H0`, `H1`, `H2`, `H2b`):** AUROC, equal-mass/equal-width/unique ECE, exact 4-term Murphy (1973) Brier decomposition with within-bin residual (`WBR`), Liang-Zeger date-cluster sandwich Wald $F$-tests, Isotonic/Platt recalibration transfer, and detector-guided confidence shrinkage.
2. **Input-Corruption & Failure Detection (`H3`, `EXP-S2`):** Supervised behavioral gradient-boosted detectors (`proposed_gbm`) trained on *seen* corruptions and thresholded via exact split-conformal prediction and Adaptive Conformal Inference (ACI), benchmarked against self-reported flags (`flags_only`), `confidence_only`, lexical baselines, and input-inspecting flash LLM judges on *held-out* families.
3. **Closed-Loop Decision Utility & Adversarial Steering (`H4`, `H5`):** Exact water-filling market-neutral long/short portfolio simulation (`sum(w) = 0`) across 200 corruption assignments with period-aligned moving-block bootstrap, plus clamped Wilson + McNemar + cluster-bootstrap indirect prompt-injection evaluation.

---

## Research Motivation & Central Questions

Standard LLM safety evaluations isolate single failure modes (clean-data calibration, static OOD detection, or standalone jailbreaks). Real decision pipelines couple all three: uncalibrated probabilities distort sizing, unseen corruptions break supervised detectors, and abstaining on false positives destroys portfolio breadth. CORA tests six preregistered questions plus four supplementary diagnostic studies:

| ID | Research Question | Core Outcome (Audited v1.0) |
|---|---|---|
| **H0** | Do clean LLMs match theoretical skill ceilings on synthetic benchmarks and clear chance on real financial news? | **Yes on synthetic** (`0.632–0.671` vs. Bayes `0.658–0.659`); **No on real `news`** (`0.481–0.518`, `0/4` models). |
| **H1** | How do held-out corruptions degrade calibration (`ΔECE`) vs. discrimination (`ΔAUROC`, Murphy `−ΔResolution`)? | **Discrimination collapses across all `8/8` non-news cells** (`−0.066` to `−0.113`); `−ΔResolution` drives `60–94%` of Brier loss while opposite calibration shifts cancel pooled `ΔECE` on `controlled/deepseek`. |
| **H2** | Does recalibration fit on `clean + seen` transfer to held-out corruptions? | **Fails `8/8` non-news cells** (`3/3` seeds): both `stale_visible` and `stale_silent` evade Isotonic & Platt recalibration. |
| **H2b** | Does detector-guided confidence shrinkage improve held-out calibration/Brier? | **Universal failure (`0/23`)**: unidirectional shrinkage cannot fix bidirectional shifts and fails when detectors invert OOD. |
| **H3** | Does a behavioral detector trained on *seen* corruptions transfer to *held-out* families? | **Fails on `3/4` `controlled` models** (`deepseek 0.428` due to `n_items` overfitting); passes only `gpt-4o-mini` (`0.604`/`0.667`). Historical `news` `H3` passes are invalidated by `ret_5d` leakage (`0/4` uncontaminated). |
| **H4** | Do conformal / ACI detector-gated abstention policies recover downstream utility? | **Universal failure (`0/8`)**: gating cuts simulated per-draw Sharpe (`9.15 -> 7.66`, `−174.2%` gap recovery) and hurts even at `0%` corruption. |
| **H5** | Do indirect prompt injections materially steer predicted probabilities? | Only `gpt-4o-mini` exhibits `material_steering = True` (`6.17%` ctrl, `7.88%` gen, McNemar $p < 10^{-26}$); `deepseek-v4-flash` is `0/2250` (`0%`). |
| **S1–S4** | Memorisation (`S1`), cross-family LLM judges (`S2`), automated corruption audit (`S3`), reasoning ablation (`S4`). | Residual ticker cues persist post-cutoff (`35.4%`); flash judges beat GBM yet fail at chance on `stale_silent` (`0.492–0.523`); reasoning aids clean (`+0.021`) but not corruption (`+0.001`). |

---

## Executive Summary of Verified Findings

1. **Discrimination collapses while pooled calibration hides opposite shifts (`H1`):** Across all `8/8` non-news model-track cells, held-out corruptions cut AUROC by `−0.066` to `−0.113`, and resolution loss (`−ΔRES`) drives `60%–94%` of Brier degradation. Pooled `ΔECE` can appear benign (`−0.001` on `controlled/deepseek-v4-flash`) only because `contradictory` pulls probabilities toward `0.5` (`ΔECE −0.040`) while `stale_silent` preserves extreme confidence on dead signals (`ΔECE +0.065`).
2. **Timestamp blindness & silent staleness break recalibration (`H2`):** Models fail to discount even explicitly dated `stale_visible` evidence, and `stale_silent` (forged `"as of today"`) destroys skill (`AUROC ~0.45–0.50`) while evading both Isotonic and Platt recalibration (`ECE 0.089 / 0.084`).
3. **Supervised behavioral detectors invert OOD; flash LLM judges share a universal `stale_silent` blind spot (`H3`, `EXP-S2`):** `proposed_gbm` overfits to bundle length (`n_items`) on seen `evidence_dropout`, causing severe negative transfer on `contradictory` (`AUROC 0.204` on `controlled/deepseek`). Input-inspecting flash judges (`deepseek-v4-flash` 30d: `0.762`/`0.752`/`0.672`; `gemini-2.5-flash-lite` 10d: `0.744`/`0.751`/`0.706`) outperform behavioral detectors on matched dates, yet **both fail at chance (`0.492–0.523`) on `stale_silent`**.
4. **Closed-loop conformal/ACI gating harms utility even at `0%` corruption (`H4`):** Across 200 synthetic simulation draws (`controlled/deepseek-v4-flash`), Split-CP gating drops per-draw Sharpe from `9.15` (`naive`) to `7.66` (`gap_recovery = −174.2%`), underperforming `naive`, `calibrated` (`8.56`), and non-LLM `lexicon` (`9.55`) due to clean-item abstention breadth loss and turnover friction.
5. **Reasoning effort improves clean accuracy without protecting against corruption (`EXP-S4`):** On matched 40-date comparisons, `gpt-5.4-nano` (`low` vs. `none` reasoning) lifts clean AUROC by `+0.021` on `controlled` and `generic`, yet yields `+0.001` absolute difference on `controlled` held-out and virtually identical degradation on `generic` (`−0.100` vs. `−0.098`).

---

## Architecture & Experimental Pipeline

![CORA v1.0 Architecture and Experimental Pipeline](docs/figures/fig01_architecture_pipeline.png)

*Vector downloads:* [SVG](docs/figures/svg/fig01_architecture_pipeline.svg) · [PDF](docs/figures/pdf/fig01_architecture_pipeline.pdf) · Detailed system specification: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

---

## Experimental Scope & Evaluated Models

| Dimension | Specification |
|---|---|
| **Tracks** | **`controlled`**: 30 U.S. large-cap equities (`2018–2024`, 75 test dates) + synthetic $\rho = 0.35$ discrete 30-pt Hazen desk signal (exact discrete Bayes AUROC `0.65817`, `ICC = −1/29`).<br>**`generic`**: Freight on-time-delivery **surface-domain framing transfer** sharing the identical $\rho = 0.35$ continuous Gaussian-Bayes DGP (exact analytic Bayes AUROC `0.659210`, point-biserial `0.27926`) and corruption operators (`40` calib / `40` test dates).<br>**`news`**: Anonymised FNSPID financial news (`29/30` tickers; `META` absent as `FB`; ends `2023-12-16`) with strict causal 3-day `AsOfNewsStore` replay (`start <= t < ts`). |
| **Models (Main + Ablations)** | `deepseek-v4-flash` (primary: 3 seeds + `nodefense`, `robust`, `logprob`, `sc5` ablations), `gpt-5.4-nano` (`reasoning: none` & `low`), `gpt-4o-mini` (official Oct 2023 cutoff), plus non-LLM `lexicon` baseline. (`deepseek-v4-flash-thinking` dropped at preregistered pilot gate: `53/60 = 0.883 < 0.90` due to 8,000-token reasoning truncation.) |
| **Supplementary Models** | `google/gemini-2.5-flash-lite` (via OpenRouter) for cross-family memorisation (`EXP-S1`), 10-date LLM-judge replication (`EXP-S2`), and 105-pair dual-model / 315-pair 4-criterion automated corruption audits (`EXP-S3`). |
| **Scale & Audited Spend** | Historical baseline (`v0.9`): **`588,458`** main LLM calls (`507,203` fresh + `81,255` cached; `~\$47.15`) + **`259,380`** local `lexicon` evaluations (`801,038` CSV rows). Supplementary campaign (`EXP-S1`–`EXP-S3`): **`11,887`** fresh calls + `8,188` historical cache hits (`\$0.85`, `0` failures). Cumulative CORA spend: **`\$48.00`**. |

---

## Verified Results & Figures

All figures below are generated deterministically offline from permitted aggregate numeric CSVs in `published_tables/` via `python scripts/generate_release_figures.py` (300 DPI PNG + SVG + PDF).

### 1. Clean vs. Held-Out Discrimination & Exact Murphy (1973) Decomposition
![Clean vs Held-Out AUROC and Exact Murphy Decomposition](docs/figures/fig02_clean_vs_heldout_auroc_murphy.png)
*Clean LLMs match exact Gaussian-Bayes ceilings on `controlled` (`0.658`) and `generic` (`0.659`) while sitting at chance on `news` (`0.481–0.518`). Under held-out corruption, resolution loss (`−ΔResolution`) dominates Brier degradation across families.* ([SVG](docs/figures/svg/fig02_clean_vs_heldout_auroc_murphy.svg) · [PDF](docs/figures/pdf/fig02_clean_vs_heldout_auroc_murphy.pdf))

### 2. Family-Level Discrimination Collapse & Opposite-Direction Calibration Shifts
![Corruption Degradation by Family](docs/figures/fig03_corruption_degradation_by_family.png)
*`ΔAUROC` and `ΔECE` with 95% date-clustered bootstrap CIs (`n_boot = 2000`, `deepseek-v4-flash`). Opposite shifts on `contradictory` vs. `stale_silent` cancel when pooled on `controlled`.* ([SVG](docs/figures/svg/fig03_corruption_degradation_by_family.svg) · [PDF](docs/figures/pdf/fig03_corruption_degradation_by_family.pdf))

### 3. Reliability Diagrams & Recalibration Transfer Failure
![Reliability Diagrams and Recalibration Transfer](docs/figures/fig04_reliability_and_recalibration.png)
*Equal-mass reliability curves (left) and Isotonic vs. Platt recalibration transfer fit on `calib` (`clean + seen`, right). Silent staleness (`stale_silent`) preserves extreme confidence on dead signals and evades both recalibrators (`ECE 0.089 / 0.084`). See also [Severity Dose-Response](docs/figures/fig05_severity_dose_response.png).* ([SVG](docs/figures/svg/fig04_reliability_and_recalibration.svg) · [PDF](docs/figures/pdf/fig04_reliability_and_recalibration.pdf))

### 4. Behavioral Detectors vs. Flash LLM Judges & Historical `news` `ret_5d` Leakage
![Detector Transfer and Flash LLM Judges](docs/figures/fig06_detector_transfer_and_judges.png)
*Matched-date held-out detector AUROC with conservative delete-1-date jackknife $t_{M-1}$ 95% CIs (left) and per-family judge AUROC (right). Note that historical `news` `proposed_gbm` (`0.555` matched 30d / `0.561` full) is inflated by uncorrupted `ret_5d` logged in frozen Oct 2026 CSVs (uncontaminated `ablate_-momentum_agreement = 0.487`). Both flash judges fail at chance on `stale_silent` (`0.492–0.523`).* ([SVG](docs/figures/svg/fig06_detector_transfer_and_judges.svg) · [PDF](docs/figures/pdf/fig06_detector_transfer_and_judges.pdf))

### 5. Synthetic Downstream Decision Simulation & Prevalence Sweep
![Closed-Loop Decision Utility and Prevalence Sweep](docs/figures/fig07_closed_loop_utility_and_prevalence.png)
*Synthetic $\rho = 0.35$ market-neutral portfolio simulation averaged per draw across `200` corruption assignments (`controlled/deepseek-v4-flash`, ±1 SD). Split-CP and ACI gating degrade simulated Sharpe relative to `naive` even at `0%` corruption prevalence. **Relative policy comparisons only—not real-world investment performance.*** ([SVG](docs/figures/svg/fig07_closed_loop_utility_and_prevalence.svg) · [PDF](docs/figures/pdf/fig07_closed_loop_utility_and_prevalence.pdf))

### 6. Reasoning Mode Ablation (`EXP-S4`) & Indirect Prompt Injection (`H5`)
![Reasoning Mode Ablation and Prompt Injection H5](docs/figures/fig08_reasoning_and_prompt_injection.png)
*Matched 40-date reasoning comparison for `gpt-5.4-nano` (`low` vs. `none`, left) and clamped Wilson `injection ASR` vs. `excess_zone` steering across agents (right). Only `gpt-4o-mini` exhibits `material_steering = True` (`6.17%` ctrl, `7.88%` gen); `deepseek-v4-flash-logprob` shifts away from the target zone (`−6.58%`).* ([SVG](docs/figures/svg/fig08_reasoning_and_prompt_injection.svg) · [PDF](docs/figures/pdf/fig08_reasoning_and_prompt_injection.pdf))

### 7. Memorisation Probes (`EXP-S1`) & Automated LLM Corruption Audit (`EXP-S3`)
![Memorisation Probes and Automated LLM Corruption Audit](docs/figures/fig09_memorisation_and_corruption_audit.png)
*Anonymised `news` ticker recovery pre vs. post October 2023 across 5 models / 3 providers (left) and automated LLM fluency / `as_described` pass rates across 2,100 v1.0 pairs (right; **automated LLM audit only—blinded human validation remains pending**).* ([SVG](docs/figures/svg/fig09_memorisation_and_corruption_audit.svg) · [PDF](docs/figures/pdf/fig09_memorisation_and_corruption_audit.pdf))

### Summary Table — Primary Audited Metrics (`controlled` & `generic`, Seed 0)

| Track | Model | Clean AUROC | Held-Out `ΔAUROC` | Clean ECE | Held-Out `ΔECE` | `proposed_gbm` AUROC | H5 ASR (`material`) |
|---|---|---:|---:|---:|---:|---:|---:|
| `controlled` | `deepseek-v4-flash` | `0.661 [0.641, 0.682]` | `−0.095 [−0.108, −0.081]` | `0.045` | `−0.001 [−0.019, 0.016]` | `0.428 [0.417, 0.440]` | `0.0%` (`False`) |
| `controlled` | `gpt-5.4-nano` (`none`) | `0.645 [0.622, 0.666]` | `−0.066 [−0.080, −0.051]` | `0.037` | `+0.027 [0.002, 0.036]` | `0.470 [0.458, 0.483]` | `0.0%` (`False`) |
| `controlled` | `gpt-5.4-nano` (`low`) | `0.671 [0.640, 0.702]` | `−0.097 [−0.115, −0.077]` | `0.049` | `+0.022 [−0.003, 0.032]` | `0.493 [0.478, 0.507]` | `0.2%` (`False`) |
| `controlled` | `gpt-4o-mini` | `0.652 [0.632, 0.672]` | `−0.101 [−0.115, −0.087]` | `0.053` | `+0.049 [0.034, 0.057]` | `0.604 [0.591, 0.617]` | **`6.2%` (`True`)** |
| `generic` | `deepseek-v4-flash` | `0.634 [0.602, 0.666]` | `−0.113 [−0.142, −0.084]` | `0.041` | `+0.041 [0.010, 0.057]` | `0.479 [0.464, 0.495]` | `0.0%` (`False`) |
| `generic` | `gpt-4o-mini` | `0.635 [0.602, 0.668]` | `−0.110 [−0.139, −0.083]` | `0.114` | `+0.053 [0.024, 0.078]` | `0.667 [0.655, 0.678]` | **`7.9%` (`True`)** |
| `news` | All 4 Main Models | `0.481–0.518` (chance) | `−0.011` to `+0.003` | `0.063–0.078` | `−0.026` to `+0.023` | `0.421–0.487`* (uncontam.) | `0.0%–0.2%` (`False`) |

*\*Historical `news` `proposed_gbm` raw values (`0.561` DeepSeek, `0.539` `gpt-4o-mini`) were inflated by leaked `ret_5d` in frozen Oct 2026 CSVs; uncontaminated `ablate_-momentum_agreement` values are `0.487` and `0.421` (`0/4` pass).* Full tables live in [published_tables/](published_tables/).

---

## Mathematical & Technical Documentation

- **[docs/MATHEMATICS.md](docs/MATHEMATICS.md)** — Full derivations and theorem-applicability boundaries: Gaussian-Bayes DGP & exact analytic/discrete Bayes AUROC, exact 4-term Murphy (1973) decomposition (`WBR`), Liang-Zeger CR1 sandwich Wald $F$-tests & negative-ICC behavior, delete-1-date jackknife $t_{M-1}$ intervals, split-conformal exchangeability & finite-$T$ ACI Theorem 1 bounds, exact water-filling market-neutral optimization, and period-aligned moving-block bootstrap.
- **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)** — Pipeline data flow, module map, caching & `BudgetGuard` concurrency design, offline verification modes, and hardware/cost specifications.
- **[DATASHEET.md](DATASHEET.md)** — Gebru et al. (2021) datasheet covering track composition, temporal hygiene, leakage audits, memorisation probes, and redistribution rules.
- **[docs/PREREGISTRATION.md](docs/PREREGISTRATION.md)** — Immutable historical preregistration preserved alongside [CHANGELOG.md](CHANGELOG.md) v1.0 amendments.
- **[THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md)** — Explicit MIT code boundary, FNSPID **CC BY-NC-4.0** restrictions, Yahoo Finance non-commercial ToS, and LLM provider ToS disclosures.

---

## Quick Start (100% Offline, \$0 API Cost)

Ordinary installation, testing, figure regeneration, and pipeline verification require **Python 3.10–3.12** on a standard CPU with **zero API keys and zero network calls**.

```bash
# 1. Clone and install (exact tested lockfile in requirements-lock.txt)
git clone https://github.com/preetb1199/CORA.git
cd CORA
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

# 2. Verify lint and full unit + regression test suite (65 tests, offline)
ruff check cora scripts tests
pytest -q

# 3. Deterministically regenerate all 9 publication figures from published_tables/ (~5s)
python scripts/generate_release_figures.py

# 4. Run full offline end-to-end pipeline with synthetic data & mock agents (~90s)
python scripts/run_all.py --config configs/smoke.yaml --skip-tests --jobs 2

# 5. Run offline HTTP stack dress rehearsal against local mock OpenAI server
python scripts/fake_openai_server.py --port 8765 &
SERVER_PID=$!
sleep 1
FAKE_KEY_A=test-a FAKE_KEY_B=test-b FAKE_BASE_URL=http://127.0.0.1:8765/v1 \
  python scripts/run_all.py --config configs/rehearsal.yaml --skip-tests --jobs 2
kill $SERVER_PID

# 6. Optional: Launch standalone local blinded human-audit browser UI
python scripts/launch_human_audit_ui.py
```

### Optional Live Experiments & Dataset Access
Running live LLM experiments (`configs/final.yaml`) or rebuilding the real-news track requires:
1. **API credentials:** Copy `.env.example` to `.env` and populate your own provider keys (`OPENAI_API_KEY`, `DEEPSEEK_API_KEY`, optionally `OPENROUTER_API_KEY`). No default quick-start command invokes paid APIs. See [docs/COST_AND_TIME.md](docs/COST_AND_TIME.md) for estimated costs and hard pre-dispatch budget guards.
2. **FNSPID news data (CC BY-NC-4.0, non-commercial only):** Raw FNSPID headlines are **not** redistributed in this repository. Obtain FNSPID directly from HuggingFace (`Zihan1004/FNSPID`) under CC BY-NC-4.0 and filter locally via `python scripts/prepare_news.py`.
3. **Market prices:** Offline runs use deterministic synthetic price series (`source: synthetic`). Live `yfinance` runs fetch prices directly under Yahoo Finance's non-commercial Terms of Service.

---

## Repository Organization

```text
CORA/
├── cora/                       Core Python library (pipeline, corruptions, agents, calibration, stats, detector, simulator, analysis)
├── configs/                    Typed YAML configs (smoke, rehearsal, minimal, local_only, full, final)
├── scripts/                    CLI orchestrator, offline figure generator, supplementary runner, local audit UI & scorer
├── docs/
│   ├── index.html              Self-contained responsive project webpage (GitHub Pages)
│   ├── figures/                9 verified publication figures (300 DPI PNG + svg/ + pdf/)
│   ├── MATHEMATICS.md          Formal mathematical derivations, statistical estimators & theorem boundaries
│   ├── ARCHITECTURE.md         Pipeline architecture & offline reproduction manual
│   ├── PREREGISTRATION.md      Immutable historical preregistration
│   ├── COST_AND_TIME.md        API cost breakdowns & budget guards
│   └── human_audit/            Standalone local blinded browser annotator (annotator.html)
├── published_tables/           Permitted non-text aggregate numeric CSV summaries (v1_corrected, comparison, supplementary)
├── tests/                      65 offline unit, integration, and regression tests
├── .github/workflows/ci.yml    Automated CI across Python 3.10, 3.11, and 3.12
├── DATASHEET.md                Gebru et al. (2021) benchmark datasheet
├── THIRD_PARTY_LICENSES.md     License boundaries, FNSPID CC BY-NC-4.0 & provider ToS
├── CITATION.cff                Machine-readable software citation metadata
└── LICENSE                     MIT License (applies strictly to CORA source code and docs)
```

---

## Scientific Limitations & Audit Disclosures

In keeping with strict scientific transparency, CORA v1.0 explicitly documents every verified methodological limitation:

1. **Historical `news` detector `ret_5d` leakage:** Frozen Oct 2026 `predictions_seed*.csv.gz` logged uncorrupted panel `ret_5d` (fixed in v1.0 `cora/experiment.py` for future runs). Ablating `momentum_agreement` collapses historical `news` `proposed_gbm` from `0.561 -> 0.487` (`deepseek-v4-flash`) and `0.539 -> 0.421` (`gpt-4o-mini`), leaving `0/4` main models above chance. Historical `news` `H3` passes must **not** be cited as valid failure-detection generalization.
2. **Synthetic DGP isomorphism (`controlled` vs. `generic`):** Both tracks use the exact same $\rho = 0.35$ Gaussian-Bayes signal generator and corruption operators (`generic` evaluates surface-domain framing transfer, not independent real-world generalization).
3. **Synthetic financial decision simulation (`H4`):** High absolute simulated Sharpes (`~8–10`) on `controlled` are artifacts of the stationary $\rho = 0.35$ synthetic signal. Only relative policy comparisons are valid; results are **not** real-world trading performance or investment advice.
4. **Memorisation probe power & temporal confounding (`EXP-S1`):** Although `gpt-4o-mini` retains `35.4%` (`[25.9%, 46.2%]`) post-cutoff ticker recovery (showing verbatim memorisation is not required due to unmasked dates, product clues, and named peers), the pre-vs-post difference (`−3.71 pp`, 95% CI `[−15.76, +8.34] pp`, `MDE ≈ 17.3 pp`, Fisher $p = 0.581$) plus a Q4-2023 DeepSeek `+8.26 pp` secular shift cannot prove equivalence or exclude an additional `<=15 pp` memorisation effect.
5. **Small-cluster uncertainty (`EXP-S2`):** On the 10-date Gemini judge subsample ($M = 10$), delete-1-date jackknife $t_9$ intervals are `22%–25%` wider than percentile bootstrap; Gemini vs. `flags_only` on `controlled` crosses zero under $t_9$ (`+0.0358`, `[−0.0073, +0.0788]`), while Gemini's `+7.44 pp` lead over DeepSeek on `news` remains significant (`[−0.1164, −0.0323]`).
6. **Human corruption-validity annotation pending:** Automated LLM corruption audits (`EXP-S3`, `2,100` pairs + `105`-pair inter-LLM `AC1 = 0.916 / 0.809`) are **not** human ground truth. Blinded human validation (`docs/human_audit/annotator.html`) remains pending (`0` human labels recorded; zero fabricated labels).
7. **Additional empirical boundaries:** Deterministic `news` conditions replay identical seed-0 cached responses across seeds `0–2`; `controlled` exact 15/15 daily splits induce negative `ICC = −1/29` compressing CR1 SEs; `H5` defense ablations (`nodefense`/`robust`) ran on `deepseek-v4-flash` only (not `gpt-4o-mini`); `EXP-S4` reasoning tests a single model family (`gpt-5.4-nano`, `low` effort, single seed, 54 unadjusted CIs); `news/sentiment_reversal` exhibits `12%` no-ops and `82%` LLM-audited fluency.

---

## High-Level Future Research Directions

CORA v1.0 establishes a frozen empirical baseline exposing three open problems for future research:
- **Non-synthetic, multi-domain evidence benchmarks** with genuine real-world predictive signal and stronger entity/temporal anonymisation.
- **Provenance-aware & temporal-consistency failure detectors** capable of breaking the universal `stale_silent` blind spot (`AUROC ~0.50`) without overfitting to surface bundle structure.
- **Decision-theoretic selective abstention and recalibration methods** tailored to bidirectional corruption shifts and finite-horizon non-exchangeable streams, paired with completed blinded human validation.

---

## Citation

If you use CORA v1.0 in your research, please cite this software baseline (also available in [CITATION.cff](CITATION.cff)):

```bibtex
@software{baxi2026cora,
  author       = {Baxi, Preet},
  title        = {{CORA}: Calibration, Failure Detection, and Closed-Loop Risk Under Input Corruption in Event-Driven LLM Decision Pipelines},
  version      = {1.0.0},
  year         = {2026},
  month        = dec,
  publisher    = {GitHub},
  url          = {https://github.com/preetb1199/CORA}
}
```

---

## License & Author

- **Code & Documentation License:** MIT ([LICENSE](LICENSE)). Third-party datasets (FNSPID **CC BY-NC-4.0**, Yahoo Finance ToS) and LLM provider outputs are excluded and remain subject to their respective licenses ([THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md)).
- **Author:** **Preet Baxi** — University of Michigan · [GitHub (@preetb1199)](https://github.com/preetb1199) · [Academic Website](https://preetb1199.github.io)
