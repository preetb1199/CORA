# Datasheet for CORA v1.0 Benchmark & Evaluation Artifacts

Adapted from Gebru et al. (2021), *Datasheets for Datasets*.

## 1. Motivation & Scope
- **Purpose:** CORA evaluates how realistic input corruptions (`numeric_noise`, `evidence_dropout`, `stale_visible`, `stale_silent`, `contradictory`, `sentiment_reversal`, `prompt_injection`) propagate through event-driven LLM decision pipelines into probabilistic calibration, discrimination, input-corruption detection, and simulated closed-loop risk.
- **Maintainer:** Preet Baxi (University of Michigan).
- **Historical vs. Supplementary Expenditure:** Historical Oct 11–12, 2026 run (`588,458` main LLM calls + `780` pilot + partial studies) totaled `~$47.15`; Task 2 Strategy B supplementary campaign (`11,887` fresh calls + `8,188` historical cache hits + `1,041` dedup hits across OpenAI, DeepSeek, and OpenRouter/Gemini) totaled `$0.848579` (`$47.998579` cumulative CORA spend).

## 2. Composition & Tracks
1. **`controlled` (Known-Truth Synthetic Signal + Real Market Returns):** 30 U.S. large-cap equities (`2018-01-01`..`2024-07-31`), 5-day non-overlapping cross-sectional median labels (`ICC = -1/29`), synthetic desk score $S = \rho U + \sqrt{1-\rho^2}\varepsilon$ ($\rho = 0.35$, 30-pt Hazen scores; exact discrete Bayes AUROC `0.65817`), 2 templated headlines, and real trailing price context (`ret_5d`, `ret_20d`, `vol_20d`).
2. **`generic` (Synthetic Surface-Domain Framing Transfer):** Freight on-time-delivery framing using the exact same $\rho = 0.35$ Gaussian-Bayes signal generator ($U \sim \mathcal{N}(0,1)$, exact analytic Bayes AUROC `0.659210`, point-biserial `0.27926`) and identical corruption operators, paired with 3 independent uniform ops covariates (`40` calib + `40` test dates; no stress split or closed loop). *Note: Tests surface-domain framing transfer, not an independent real-world data distribution.*
3. **`news` (Real Financial News Negative Control):** Anonymised FNSPID headlines over a strict causal 3-trading-day as-of lookback (`start <= t < ts`). Historical `fnspid_30.csv` (`137,361` rows) covers **29/30 tickers** (`META` absent because FNSPID indexes `FB` and alias normalization defaulted to off) and truncates on `2023-12-16` (omitting 6.5 months of 2024 test dates). Clean skill is at chance (`AUROC 0.481–0.518`, `H0` fails `4/4` models).

## 3. Data Integrity, Temporal Hygiene & Memorisation Findings
- **FNSPID Tail Wraps:** `50` upstream backward-shifted daily market wraps in `2023-12-11`–`2023-12-16` affected 1 test date (`2023-12-15`, 10 bundles); excluding `2023-12-15` changes `0` verdicts. v1.0 adds `filter_retrospective_future_dates()` (including Dec-to-Jan year rollover handling).
- **Frozen `ret_5d` Leakage in Historical `news` `H3`:** Historical `predictions_seed*.csv.gz` logged uncorrupted panel `ret_5d` (fixed in v1.0 `cora/experiment.py` for live runs). Removing leaked `momentum_agreement` collapses historical `news` `proposed_gbm` AUROC below chance (`0.561 -> 0.487` DeepSeek; `0.539 -> 0.421` `gpt-4o-mini`; `0/4` main agents clear chance on `news` without leaked `ret_5d`).
- **Cross-Seed Cache Replay on `news`:** Deterministic `news` conditions (`clean`, `stale_visible`, `stale_silent`, `sentiment_reversal`) replay `98.98%–100.0%` identical seed-0 cached responses across seeds `0–2`. Multi-seed variance on `news` therefore reflects corruption-RNG + detector-seed variation on a single fixed LLM response stream, not 3 independent inference replications.
- **Memorisation & Residual Anonymisation Cues (`EXP-S1`, `3,000` calls across 5 models / 3 families):**
  - `controlled` ticker accuracy sits near `3.33%` chance (`2.3%–3.0%` OpenAI, `6.0%` DeepSeek, `6.3%` Gemini).
  - `news` ticker accuracy is `23.0%–44.0%` across all 5 models due to unmasked dates, product/sector clues, and peer mentions; on `gpt-4o-mini` (official Oct 2023 cutoff), post-cutoff Q4-2023 accuracy remains `35.4%` (`[25.9%, 46.2%]`), showing verbatim pre-cutoff memorisation is not strictly required, though the wide pre-vs-post difference CI (`[-15.8, +8.3] pp`, `p = 0.581`) cannot establish equivalence or exclude an additional memorisation component.
  - Naive `year` accuracy against `1/7 = 14.3%` is **refuted as a memorisation metric**: models default heavily to `"2023"` or `"2024"` (`gpt-4o-mini` predicts `"2023"` on `100%` of `controlled` bundles, `balanced_accuracy = 0.500`; all 5 models have `balanced_accuracy <= 0.50` on `controlled/year`).

## 4. Preprocessing, Amendments & Versioning
- Historical outputs (`results/final/`), `docs/PREREGISTRATION.md`, and `results/final/prereg.lock` remain untouched (`5/5` SHA-256 verified).
- All v1.0 mathematical, statistical, and engineering amendments are documented in [CHANGELOG.md](CHANGELOG.md) and [docs/MATHEMATICS.md](docs/MATHEMATICS.md).

## 5. Uses, Limitations & Redistribution Rules
- **Intended Use:** Reproducible research on LLM calibration, failure/corruption detection, and decision robustness under unreliable inputs. **Not** intended for real-world financial trading or investment advice (controlled-track Sharpes reflect a synthetic signal).
- **Human Validation Status:** Blinded human corruption-validity annotation (`105` primary + `105` expansion pairs sampled from the frozen v0.9 corpus) remains **pending** (`0` human labels fabricated). Automated LLM corruption audits (`EXP-S3`, `2,100` v1.0 pairs + `105` v0.9 dual-model overlap + `315` Gemini diagnostics) are strictly separated from human ground truth.
- **Distribution & Licensing:** Raw FNSPID news (**CC BY-NC-4.0**), Yahoo Finance prices (non-commercial ToS), SQLite LLM caches, raw completion CSVs, and `.pkl` files are **excluded** from the public repository. See [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md). Only source code (MIT), offline demos, human-audit UI tooling (`annotator.html`, `launch_human_audit_ui.py`, `score_human_audit.py`), and non-text aggregate numeric summary tables (`published_tables/`) are publicly distributed.
