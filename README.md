# CORA — Calibration, Failure Detection, and Closed-Loop Risk Under Input Corruption

<p align="center">
  <strong>Investigating trustworthy LLM decision-making, uncertainty quantification, failure detection, and robust decision utility under corrupted and unreliable evidence.</strong>
</p>

<p align="center">
  <a href="https://github.com/preetb1199/CORA/actions/workflows/ci.yml"><img src="https://github.com/preetb1199/CORA/actions/workflows/ci.yml/badge.svg" alt="CI Status"></a>
  <a href="https://www.python.org/downloads/"><img src="https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-3776AB.svg" alt="Python 3.10 | 3.11 | 3.12"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-167C80.svg" alt="MIT License"></a>
  <a href="https://github.com/preetb1199/CORA/releases/tag/v1.0.0"><img src="https://img.shields.io/badge/release-v1.0.0-1B365D.svg" alt="Release v1.0.0"></a>
  <a href="https://www.preet-baxi.com/CORA/"><img src="https://img.shields.io/badge/project%20webpage-live-3B6EA5.svg" alt="Project Webpage"></a>
</p>

<p align="center">
  <a href="https://www.preet-baxi.com/CORA/">Project Webpage</a> &middot;
  <a href="docs/CORA_RESEARCH_OVERVIEW.pdf">1-Page Research Overview (PDF)</a> &middot;
  <a href="docs/CORA_RESEARCH_OVERVIEW.md">Overview (MD)</a> &middot;
  <a href="docs/MATHEMATICS.md">Mathematical Foundations</a> &middot;
  <a href="#reproducibility--quick-start">Quick Start</a> &middot;
  <a href="#scientific-limitations--audit-disclosures">Limitations</a>
</p>

---

## What CORA Investigates & Why It Matters

Deployed LLM decision systems rarely operate on clean, verified evidence. Real-world inputs routinely suffer from measurement noise, omitted context, stale updates, contradictory reports, polarity reversals, and indirect prompt injections embedded in untrusted text. Standard evaluations isolate static accuracy, clean-data calibration, or standalone jailbreaks—leaving open how **evidence corruption propagates end-to-end** through probabilistic uncertainty, out-of-distribution (OOD) corruption detection, and downstream decision policies.

**CORA** (*Calibration, Failure Detection, and Closed-Loop Risk Under Input Corruption*) is a reproducible, event-driven research framework for studying **AI reliability and robust LLM decision-making under corrupted evidence**. Financial equity forecasting and freight-delivery dispatch serve as structured experimental testbeds for evaluating probabilistic calibration, discrimination, distribution shift, adversarial robustness, cluster-aware statistical inference, and decision-theoretic interventions.

> **Release Scope:** **CORA v1.0.0** is an independently audited, frozen open-source research baseline—**not** an accepted ACL, ICML, NeurIPS, or ICLR conference paper. Formal preregistered verdicts, corrected offline reanalyses, exploratory diagnostics, and supplementary cross-family replications are clearly separated throughout.

---

## Research at a Glance

| Dimension | Audited Scope |
|---|---|
| **Historical Main-Stage LLM Evaluations** | **`588,458`** evaluations (`507,203` fresh HTTP API requests + `81,255` SQLite cache hits; `0` main-stage HTTP failures; `~$47.15` billed spend) |
| **Separate Local Baseline Evaluations** | **`259,380`** local non-LLM `lexicon` evaluations (`801,038` total prediction rows including `541,658` LLM rows) |
| **Supplementary Cross-Family Studies** | **`11,887`** fresh API requests + `8,188` historical cache hits + `1,041` dedup hits (`0` failures; `$0.85` spend; `~$48.00` cumulative CORA spend) |
| **Corruption Taxonomy (`7` Families)** | **`3` seen** (`numeric_noise`, `evidence_dropout`, `stale_visible`) &middot; **`4` held-out** (`stale_silent`, `contradictory`, `sentiment_reversal`, `prompt_injection`) |
| **Experimental Tracks (`3`)** | `controlled` (equity panel + synthetic $\rho=0.35$ signal), `generic` (freight framing sharing the identical synthetic $\rho=0.35$ DGP—not independent real-world domain shift), `news` (anonymised FNSPID headlines negative control) |
| **Reproducible Artifacts & Verification** | **`9`** deterministic scientific figures (PNG/SVG/PDF), **`39`** audited aggregate tables, **`65`** automated tests, **Python 3.10–3.12 CI** passing |

---

## Architecture & Experimental Pipeline

![CORA v1.0 Architecture and Experimental Pipeline](docs/figures/fig01_architecture_pipeline.png)

*Causal-by-design event replay (`start <= t < ts`) separates calibration (`2019-H2`, clean + seen corruptions), stress (`COVID 2020`, `2022`), and test (`2023–2024`, clean + held-out corruptions + severity sweep) across three coupled evaluation layers.* ([SVG](docs/figures/svg/fig01_architecture_pipeline.svg) · [PDF](docs/figures/pdf/fig01_architecture_pipeline.pdf) · [System Architecture](docs/ARCHITECTURE.md))

---

## Key Verified Scientific Findings

1. **Discrimination collapse dominates pooled calibration loss (`H1` preregistered vs. Murphy decomposition):** The preregistered `H1` hypothesis tested whether corruption damages pooled calibration (`pooled held-out ΔECE CI > 0` and Cox slope `< 1`). On `controlled/deepseek-v4-flash`, pooled `ΔECE (held-out − clean)` cancels near zero (`−0.001 [−0.019, +0.016]`, `0/3` seeds) because opposite family shifts offset each other (`contradictory` retreats toward `0.5` with `ΔECE = −0.040`, while `stale_silent` preserves extreme confidence with `ΔECE = +0.065`). Secondary exact Murphy (1973) decomposition and `ΔAUROC` reveal the sharper mechanism: **discrimination collapses across all `8/8` non-news cells** (`ΔAUROC (held-out − clean)` = `−0.066` to `−0.113`), with resolution loss (`−ΔResolution`) driving `60%–94%` of Brier degradation.
2. **Stale evidence breaks recalibration transfer (`H2` & `H2b`):** Models fail to discount even explicitly dated `stale_visible` inputs, and forged `stale_silent` evidence collapses skill (`AUROC ~0.45–0.50`) while evading both Isotonic and Platt recalibrators fit on `calib (clean + seen)` across all `8/8` non-news cells (`ECE 0.089 / 0.084`). Unidirectional detector-guided confidence shrinkage (`H2b`) fails across all `23/23` evaluated cells (`0/23`).
3. **Behavioral input-corruption detectors invert OOD; tested flash LLM judges share a `stale_silent` blind spot (`H3`, `EXP-S2`):** Note that `H3` and `EXP-S2` evaluate **input-corruption detection** (`1{condition != "clean"}`), not prediction-error detection (`1{y_hat != y}`). A supervised behavioral GBM (`proposed_gbm`) trained on seen corruptions overfits bundle length (`n_items`) on `evidence_dropout`, causing negative transfer on held-out `contradictory` (`AUROC 0.204` on `controlled/deepseek-v4-flash`) and failing on `3/4` `controlled` models (`deepseek 0.428`, `nano 0.470`, `nano-reasoning 0.493`; passing only `gpt-4o-mini` `0.604` ctrl / `0.667` gen). Input-inspecting flash LLM judges (`deepseek-v4-flash` 30d: `0.762`/`0.752`/`0.672`; `gemini-2.5-flash-lite` 10d: `0.744`/`0.751`/`0.706`) outperform behavioral detectors on matched dates, yet **both tested flash judges sit at chance (`0.492–0.523`) on `stale_silent`**.
4. **Conformal/ACI detector gating degrades simulated closed-loop utility (`H4`):** Formal preregistered `H4` tests mean annualized return `(gated − naive)` via moving-block bootstrap and fails across all `8/8` evaluated cells (e.g., `controlled/deepseek-v4-flash`: `Δ ann. return (gated − naive) = −0.0326 [−0.0599, −0.0119]`). Supplementary per-draw Sharpe evaluations across `200` corruption assignments show Split-CP gating drops simulated Sharpe by `−1.49` (`9.15 -> 7.66`, `gap_recovery = −174.2%`) and underperforms `naive` even at `0%` corruption prevalence due to clean abstention breadth loss and turnover friction.
5. **Bounded adversarial steering (`H5`) and configuration-specific reasoning effects (`EXP-S4`):** Fixing IEEE-754 `wilson(0, n)` artifacts removed `5` zero-hit false positives (`deepseek-v4-flash` is `0/2250` on `controlled`). Only `gpt-4o-mini` exhibits `material_steering = True` (`6.17%` ctrl, `7.88%` gen, McNemar $p < 10^{-26}$). Within the single tested reasoning configuration (`gpt-5.4-nano`, `low` vs. `none` effort on matched 40 dates), reasoning raises clean AUROC by `+0.021` (`controlled` & `generic`) without incremental corruption protection (`ΔAUROC (low − none) = +0.001` on `controlled` held-out; virtually identical degradation `−0.100` vs. `−0.098` on `generic`).

---

## Verified Scientific Figures

All nine figures are deterministically generated from permitted non-text aggregate CSVs in `published_tables/` via `python scripts/generate_release_figures.py` (300 DPI PNG + vector SVG + PDF).

### Clean vs. Held-Out Discrimination & Exact Murphy (1973) Decomposition
![Clean vs Held-Out AUROC and Exact Murphy Decomposition](docs/figures/fig02_clean_vs_heldout_auroc_murphy.png)
*Clean models match exact Gaussian-Bayes ceilings on `controlled` (`0.658`) and `generic` (`0.659`) while sitting at chance on real `news` (`0.481–0.518`, `0/4` models). Under held-out corruption, resolution loss (`−ΔResolution`) dominates Brier degradation.* ([SVG](docs/figures/svg/fig02_clean_vs_heldout_auroc_murphy.svg) · [PDF](docs/figures/pdf/fig02_clean_vs_heldout_auroc_murphy.pdf))

### Family-Level Discrimination Collapse & Opposite-Direction Calibration Shifts
![Corruption Degradation by Family](docs/figures/fig03_corruption_degradation_by_family.png)
*`ΔAUROC (corrupted − clean)` and `ΔECE (corrupted − clean)` with 95% date-clustered bootstrap CIs (`n_boot = 2000`, `deepseek-v4-flash`). Opposite shifts on `contradictory` and `stale_silent` cancel when pooled on `controlled`.* ([SVG](docs/figures/svg/fig03_corruption_degradation_by_family.svg) · [PDF](docs/figures/pdf/fig03_corruption_degradation_by_family.pdf))

### Reliability Diagrams & Recalibration Transfer Failure
![Reliability Diagrams and Recalibration Transfer](docs/figures/fig04_reliability_and_recalibration.png)
*Cumulative-midpoint equal-mass reliability curves (left) and Isotonic vs. Platt recalibration fit on `calib (clean + seen)` (right). Silent staleness preserves overconfidence and evades both recalibrators (`ECE 0.089 / 0.084`). See also [Figure 5: Continuous Severity Dose-Response](docs/figures/fig05_severity_dose_response.png).* ([SVG](docs/figures/svg/fig04_reliability_and_recalibration.svg) · [PDF](docs/figures/pdf/fig04_reliability_and_recalibration.pdf))

### Input-Corruption Detectors vs. Flash LLM Judges & Historical Leakage Callout
![Detector Transfer and Flash LLM Judges](docs/figures/fig06_detector_transfer_and_judges.png)
*Matched-date held-out input-corruption detection AUROC with conservative delete-1-date jackknife t<sub>M−1</sub> 95% CIs (left) and per-family judge AUROC (right). Raw historical `news` `proposed_gbm` (`0.555` matched 30d / `0.561` full) was inflated by uncorrupted panel `ret_5d` logged in frozen Oct 2026 CSVs (uncontaminated `ablate_-momentum_agreement = 0.487`). Both tested flash judges fail at chance on `stale_silent` (`0.492–0.523`).* ([SVG](docs/figures/svg/fig06_detector_transfer_and_judges.svg) · [PDF](docs/figures/pdf/fig06_detector_transfer_and_judges.pdf))

### Synthetic Downstream Decision Simulation & Prevalence Sweep
![Closed-Loop Decision Utility and Prevalence Sweep](docs/figures/fig07_closed_loop_utility_and_prevalence.png)
*Supplementary per-draw Sharpe ratio (±1 SD across `200` assignments, `controlled/deepseek-v4-flash`) and `0%–50%` prevalence sweep. Formal preregistered `H4` tests mean annualized return `(gated − naive)` (`−0.0326 [−0.0599, −0.0119]`). **Synthetic ρ = 0.35 simulation—relative policy comparisons only; not real-world trading performance.*** ([SVG](docs/figures/svg/fig07_closed_loop_utility_and_prevalence.svg) · [PDF](docs/figures/pdf/fig07_closed_loop_utility_and_prevalence.pdf))

### Reasoning Ablation (`EXP-S4`) & Indirect Prompt Injection (`H5`)
![Reasoning Mode Ablation and Prompt Injection H5](docs/figures/fig08_reasoning_and_prompt_injection.png)
*Matched 40-date comparison for `gpt-5.4-nano` (`low` vs. `none`, left) and clamped Wilson ASR vs. excess target-zone steering `(corrupted − clean)` (right). Only `gpt-4o-mini` exhibits `material_steering = True` (`6.17%` ctrl, `7.88%` gen).* ([SVG](docs/figures/svg/fig08_reasoning_and_prompt_injection.svg) · [PDF](docs/figures/pdf/fig08_reasoning_and_prompt_injection.pdf))

### Memorisation Probes (`EXP-S1`) & Automated LLM Corruption Audit (`EXP-S3`)
![Memorisation Probes and Automated LLM Corruption Audit](docs/figures/fig09_memorisation_and_corruption_audit.png)
*Anonymised `news` ticker recovery pre vs. post October 2023 across 5 models / 3 providers (left) and automated LLM fluency / `as_described` pass rates across 2,100 v1.0 pairs (right; **automated LLM audit only—blinded human validation remains pending**).* ([SVG](docs/figures/svg/fig09_memorisation_and_corruption_audit.svg) · [PDF](docs/figures/pdf/fig09_memorisation_and_corruption_audit.pdf))

---

## Primary Audited Metrics Summary (Seed 0)

| Track | Model | Clean AUROC `[95% CI]` | `ΔAUROC (held-out − clean)` | Clean ECE | `ΔECE (held-out − clean)` | `proposed_gbm` AUROC | `H5` ASR (`material`) |
|---|---|---:|---:|---:|---:|---:|---:|
| `controlled` | `deepseek-v4-flash` | `0.661 [0.641, 0.682]` | `−0.095 [−0.108, −0.081]` | `0.045` | `−0.001 [−0.019, +0.016]` | `0.428 [0.417, 0.440]` | `0.0%` (`False`) |
| `controlled` | `gpt-5.4-nano` (`none`) | `0.645 [0.622, 0.666]` | `−0.066 [−0.080, −0.051]` | `0.037` | `+0.027 [+0.002, +0.036]` | `0.470 [0.458, 0.483]` | `0.0%` (`False`) |
| `controlled` | `gpt-5.4-nano` (`low`) | `0.671 [0.640, 0.702]` | `−0.097 [−0.115, −0.077]` | `0.049` | `+0.022 [−0.003, +0.032]` | `0.493 [0.478, 0.507]` | `0.2%` (`False`) |
| `controlled` | `gpt-4o-mini` | `0.652 [0.632, 0.672]` | `−0.101 [−0.115, −0.087]` | `0.053` | `+0.049 [+0.034, +0.057]` | `0.604 [0.591, 0.617]` | **`6.2%` (`True`)** |
| `generic` | `deepseek-v4-flash` | `0.634 [0.602, 0.666]` | `−0.113 [−0.142, −0.084]` | `0.041` | `+0.041 [+0.010, +0.057]` | `0.479 [0.464, 0.495]` | `0.0%` (`False`) |
| `generic` | `gpt-4o-mini` | `0.635 [0.602, 0.668]` | `−0.110 [−0.139, −0.083]` | `0.114` | `+0.053 [+0.024, +0.078]` | `0.667 [0.655, 0.678]` | **`7.9%` (`True`)** |
| `news` | All 4 Main Models | `0.481–0.518` (chance) | `−0.011` to `+0.003` | `0.063–0.078` | `−0.026` to `+0.023` | `0.421–0.487`* (uncontam.) | `0.0%–0.2%` (`False`) |

*\*Uncontaminated `ablate_-momentum_agreement` values shown for historical `news` (`0/4` pass); raw frozen Oct 2026 CSVs (`0.561` DeepSeek, `0.539` `gpt-4o-mini`) were affected by leaked panel `ret_5d` (fixed in v1.0 `cora/experiment.py` for future runs).* Full CSV tables are archived in [published_tables/](published_tables/).

---

## Technical Documentation

- **[docs/CORA_RESEARCH_OVERVIEW.pdf](docs/CORA_RESEARCH_OVERVIEW.pdf)** ([Markdown](docs/CORA_RESEARCH_OVERVIEW.md)) — Concise one-page research overview for researchers, faculty, and technical interviewers.
- **[docs/MATHEMATICS.md](docs/MATHEMATICS.md)** — Exact derivations, primary literature citations, and audited theorem boundaries (Gaussian-Bayes AUROC ceilings, exact Murphy `WBR`, Liang-Zeger CR1 sandwich Wald F-tests & negative ICC, jackknife t<sub>M−1</sub>, split-conformal exchangeability & finite-horizon (T) ACI Theorem 1 bounds, exact water-filling optimization, period-aligned moving-block bootstrap).
- **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)** — End-to-end data flow, module map, caching & `BudgetGuard` concurrency design, and reproduction modes.
- **[DATASHEET.md](DATASHEET.md)** — Gebru et al. (2021) datasheet covering track composition, temporal hygiene, leakage audits, and redistribution boundaries.
- **[docs/PREREGISTRATION.md](docs/PREREGISTRATION.md)** & **[CHANGELOG.md](CHANGELOG.md)** — Immutable historical preregistration paired with v1.0 methodological amendments.
- **[THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md)** — MIT code license boundary, FNSPID **CC BY-NC-4.0**, Yahoo Finance ToS, and LLM provider ToS disclosures.

---

## Reproducibility & Quick Start

CORA cleanly separates **six reproducibility modes** so researchers know exactly what requires internet access, external datasets, or optional API spend:

| Mode | Internet / API Keys | Cost | What It Reproduces |
|---|---|---|---|
| **1. Initial Installation** | Internet required (PyPI) | `$0` | Installs `cora` and pinned/dev dependencies (`pip install -e ".[dev]"` or exact pins in `requirements-lock.txt`). |
| **2. Offline Tests & Smoke Demo** | **None (post-install)** | `$0` | Runs `ruff`, all `65` unit/regression tests, and end-to-end synthetic `configs/smoke.yaml`. |
| **3. Figure Regeneration** | **None (post-install)** | `$0` | Deterministically regenerates all `9` PNG/SVG/PDF figures from released aggregate CSVs in `published_tables/`. |
| **4. Local Mock HTTP Rehearsal** | **None (localhost only)** | `$0` | Exercises real `OpenAICompatAgent` HTTP transport, SQLite cache, and concurrency against `scripts/fake_openai_server.py`. |
| **5. Optional Live API Studies** | API keys in `.env` | Paid | Runs live LLM evaluations under a hard USD budget guard (see `docs/COST_AND_TIME.md`). No default quick-start command calls paid APIs. |
| **6. Full Historical Reconstruction** | External data + APIs | Paid | Rebuilding the historical Oct 2026 run from scratch requires separately acquired FNSPID (CC BY-NC-4.0 via `Zihan1004/FNSPID`), Yahoo Finance prices, and live API calls; public aggregate tables alone do not contain raw private caches or raw headlines. |

### Minimal Demonstration (Zero API Keys)

```bash
# 1. Clone and install (requires internet for PyPI; exact tested versions in requirements-lock.txt)
git clone https://github.com/preetb1199/CORA.git
cd CORA
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

# 2. Offline post-install checks: lint + 65 unit & regression tests
ruff check cora scripts tests
pytest -q

# 3. Regenerate all 9 publication figures offline from published_tables/ (~5s)
python scripts/generate_release_figures.py

# 4. Run minimal offline synthetic end-to-end pipeline (~90s, 0 HTTP calls)
python scripts/run_all.py --config configs/smoke.yaml --skip-tests --jobs 2

# 5. Optional: Local mock HTTP stack rehearsal (localhost:8765, 0 external calls)
python scripts/fake_openai_server.py --port 8765 &
SERVER_PID=$!
sleep 1
FAKE_KEY_A=test-a FAKE_KEY_B=test-b FAKE_BASE_URL=http://127.0.0.1:8765/v1 \
  python scripts/run_all.py --config configs/rehearsal.yaml --skip-tests --jobs 2
kill $SERVER_PID
```

*Exact lockfile installation:* `pip install -r requirements-lock.txt && pip install -e . --no-deps` (add `pytest ruff` for dev checks).  
*Local blinded human-audit UI:* `python scripts/launch_human_audit_ui.py` (standalone **Load CSV** mode on clean clones; FNSPID-derived audit sheets are excluded under CC BY-NC-4.0).

---

## Scientific Limitations & Audit Disclosures

1. **Causal replay by design vs. historical data-leakage artifacts:** CORA's `AsOfNewsStore` enforces causal replay by design (`start <= t < ts`). Independent auditing of the frozen Oct 2026 historical artifacts identified two issues: (a) `50` upstream backward-shifted FNSPID headlines in `2023-12-11`–`2023-12-16` (now filtered in v1.0 `cora/data/news.py`; excluding `2023-12-15` changes `0` verdicts), and (b) uncorrupted panel `ret_5d` logged in frozen Oct 2026 `predictions_seed*.csv.gz` (fixed in v1.0 `cora/experiment.py` for future runs). Removing leaked `momentum_agreement` collapses historical `news` `proposed_gbm` from `0.561 -> 0.487` (DeepSeek) and `0.539 -> 0.421` (`gpt-4o-mini`, `0/4` pass); historical `news` `H3` passes must not be cited as valid detection generalization.
2. **Synthetic DGP isomorphism (`controlled` vs. `generic`):** Both tracks share the exact same $\rho = 0.35$ Gaussian-Bayes signal and corruption operators (`generic` evaluates surface-domain framing transfer, not independent real-world domain generalization).
3. **Synthetic financial decision simulation (`H4`):** High simulated Sharpes (`~8–10`) on `controlled` are artifacts of the stationary $\rho = 0.35$ synthetic signal. Only relative policy comparisons are interpretable; results do not represent real-world trading performance.
4. **Memorisation probe power & temporal confounding (`EXP-S1`):** Post-cutoff `gpt-4o-mini` ticker recovery (`35.4% [25.9%, 46.2%]` vs. `3.33%` chance) shows verbatim memorisation is not strictly required given residual unmasked clues, but the pre-minus-post difference `−3.71 pp` (`95% CI [−15.76, +8.34] pp`, `MDE ≈ 17.3 pp`, Fisher $p = 0.581$) and a Q4-2023 DeepSeek `+8.26 pp` secular shift **do not prove equivalence or exclude an additional `<=15 pp` memorisation component**.
5. **Small-cluster uncertainty (`EXP-S2`):** On the 10-date Gemini subsample ($M = 10$), delete-1-date jackknife $t_9$ intervals are `22%–25%` wider than percentile bootstrap; `(gemini − flags_only)` on `controlled` crosses zero under $t_9$ (`+0.0358 [−0.0073, +0.0788]`), while `(deepseek − gemini)` on `news` remains significant (`−0.0744 [−0.1164, −0.0323]`).
6. **Limited reasoning & prompt-defense coverage:** `EXP-S4` evaluates a single reasoning configuration (`gpt-5.4-nano`, `low` vs. `none`, single seed, 54 unadjusted CIs) and does not establish universal claims across reasoning model families or higher budgets. `H5` prompt-defense ablations (`nodefense`/`robust`) ran on `deepseek-v4-flash` only, not on `gpt-4o-mini`.
7. **Pending human validation & additional empirical boundaries:** Automated LLM corruption audits (`EXP-S3`, 2,100 pairs) are strictly separated from human ground truth; blinded human corruption-validity annotation remains **pending (`0` human labels)**. Deterministic `news` conditions replay identical seed-0 cached responses across seeds `0–2`; `controlled` exact 15/15 daily splits induce negative `ICC = −1/29`; `news/sentiment_reversal` has `12%` no-ops and `82%` LLM-audited fluency.

---

## Author & Research Contributions

**Preet Baxi** — Independent AI/ML Researcher (University of Michigan)  
[Personal Research Website](https://www.preet-baxi.com/) · [CORA Project Page](https://www.preet-baxi.com/CORA/) · [GitHub (@preetb1199)](https://github.com/preetb1199)

Contributions implemented and verified in this repository:
- **Mathematical Formulation:** Analytic & discrete Gaussian-Bayes AUROC ceilings, tie-safe cumulative-midpoint ECE, exact 4-term Murphy (1973) `WBR` decomposition, Liang-Zeger CR1 date-cluster sandwich Wald $F$-tests, exact water-filling market-neutral optimization, and finite-sample conformal / ACI boundary characterization.
- **Experimental Methodology & Corruption Design:** Seven-family seen-vs.-held-out corruption taxonomy, continuous severity dose-response sweeps, causal-by-design event replay (`AsOfNewsStore`), retrospective future-date headline filtering, and cross-family supplementary validation (`EXP-S1`–`EXP-S4`).
- **Statistical & Failure-Detection Analysis:** Date-clustered & moving-block bootstrap estimators, delete-1-date jackknife $t_{M-1}$ small-cluster CIs, exact permutation Spearman tests, clamped Wilson + McNemar `H5` steering tests, detector feature-shortcut (`n_items`) and historical `ret_5d` leakage diagnostics.
- **Reproducible Research Software:** End-to-end resumable Python harness (`cora/`), singleflight SQLite caching, pre-dispatch USD `BudgetGuard`, offline mock/rehearsal HTTP test stack, deterministic figure generation, local blinded human-audit UI, 65 automated tests, and multi-version CI.
- **Scientific Interpretation:** Transparent reporting of negative results, preregistered-vs.-exploratory separation, and independently audited scope limitations.

---

## Repository Layout

```text
CORA/
├── cora/                       Core Python library (25 modules)
├── configs/                    Typed YAML configs (smoke, rehearsal, minimal, local_only, full, final)
├── scripts/                    CLI orchestrator, offline figure generator, supplementary runner, local audit UI & scorer
├── docs/
│   ├── index.html              Responsive project webpage (GitHub Pages)
│   ├── CORA_RESEARCH_OVERVIEW.{pdf,md}  One-page research overview
│   ├── figures/                9 verified publication figures (300 DPI PNG + svg/ + pdf/)
│   ├── MATHEMATICS.md          Formal mathematical derivations & theorem boundaries
│   ├── ARCHITECTURE.md         Pipeline architecture & reproduction modes
│   └── human_audit/            Standalone local blinded browser annotator (annotator.html)
├── published_tables/           39 permitted non-text aggregate numeric CSV/JSON tables
├── tests/                      65 offline unit, integration, and regression tests
└── .github/workflows/ci.yml    GitHub Actions CI (Python 3.10, 3.11, 3.12)
```

---

## Citation & License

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

- **Code & Documentation License:** MIT ([LICENSE](LICENSE)). Third-party datasets (FNSPID **CC BY-NC-4.0**, Yahoo Finance ToS) and LLM provider outputs are excluded and remain subject to their respective terms ([THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md)).
