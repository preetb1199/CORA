# CORA v1.0 — System Architecture & Reproducibility Guide

## 1. End-to-End Pipeline Architecture

![CORA v1.0 Architecture & Experimental Pipeline](figures/fig01_architecture_pipeline.png)

```text
Prices (yfinance / synthetic) ──▶ build_panel() ──▶ decision_dates(calib, stress, test)
                                                           │
News (FNSPID CSV / synthetic) ──▶ replay_news() [AsOf: start <= t < ts]
                                                           │
                                                           ▼
                                          build_items() + apply_corruption()
                                          (clean + 3 seen + 4 held-out + severity sweep)
                                                           │
                                                           ▼
                              Agents (OpenAICompatAgent + Singleflight SQLite Cache / Lexicon / Mock)
                                                           │
                                                           ▼
                 analysis.py (H0–H5, Liang-Zeger Wald, Murphy WBR, Conformal/ACI, Per-Draw Closed Loop)
                                                           │
                                                           ▼
                   report.py (CSV tables, figures, findings_final.json, RESUME_FACTS.md)
```

---

## 2. Module Responsibilities

| Module / Script | Responsibility |
|---|---|
| `cora/config.py` | Typed YAML configuration & strict schema validation (`configs/{smoke,rehearsal,minimal,full,final,local_only}.yaml`). |
| `cora/utils.py` | Deterministic seeding (`seed_for`), canonical hashing, atomic file I/O. |
| `cora/data/` | Price loading (`yfinance` or deterministic synthetic), FNSPID CSV loader, `filter_retrospective_future_dates()` (with Dec-to-Jan rollover handling), and 30-asset universe definition. |
| `cora/pipeline.py` | Causal-by-design priority-queue event loop (`DecisionTick` priority `0` < `NewsEvent` priority `1`; `AsOfNewsStore` enforces `start <= t < ts`). |
| `cora/evidence.py` | `ControlledBuilder`, `GenericBuilder`, `NewsBuilder`, and exact Bayes AUROC / point-biserial helpers. |
| `cora/corruptions.py` | 7 parameterized corruption families (3 seen, 4 held-out) with continuous severity multipliers and deterministic effectiveness logging. |
| `cora/agents/` | `ResponseCache` (thread-safe SQLite with per-key singleflight locking), backward `JSONDecoder.raw_decode` extraction, per-key `RateLimiter`, quota/auth circuit breakers (`402`/`429` balance exhaustion never coerces to numeric zeros), plus `lexicon`, `mock`, and `finbert` adapters. |
| `cora/calibration.py` | Cumulative-midpoint equal-mass ECE, equal-width/unique sensitivity ECE, exact 4-term Murphy decomposition with `WBR`, Liang-Zeger CR1 sandwich Wald $F$-tests, Isotonic & Platt recalibration. |
| `cora/stats.py` | Date-clustered bootstrap, moving-block bootstrap, exact small-sample permutation Spearman, NaN-safe Holm-Bonferroni, clamped Wilson CI, McNemar test. |
| `cora/detector.py` | Supervised `proposed_gbm` + behavioral/lexical baselines, exact split-conformal quantile, unclamped Adaptive Conformal Inference (`aci_flags`). |
| `cora/simulator.py` | Exact water-filling market-neutral long/short portfolio optimizer (`sum(w) = 0`), horizon-truncated 5-day return periods, turnover & transaction cost accounting. |
| `cora/analysis.py` | Unified H0–H5 hypothesis evaluation, stress-regime disaggregation, detector shrinkage (`H2b`), severity dose-response, and per-draw closed-loop evaluation (`H4`). |
| `cora/studies.py` | Memorisation probes (`EXP-S1`), LLM-judge upper-bound evaluation (`EXP-S2`), automated corruption validity audits (`EXP-S3`), and human-audit IAA scoring. |
| `scripts/run_all.py` | Resumable staged orchestrator (`check -> data -> pilot -> budget -> freeze -> main -> studies -> aggregate -> paper -> citations -> report`). |
| `scripts/generate_release_figures.py` | Deterministic offline regeneration of all 9 publication-quality figures (PNG, SVG, PDF) directly from `published_tables/`. |
| `scripts/run_supplementary_studies.py` | Concurrency-safe SQLite pre-dispatch `BudgetGuard` (`BEGIN IMMEDIATE` reservations enforcing a hard USD ceiling), read-only historical cache reuse, and resumable raw checkpoints. |
| `scripts/launch_human_audit_ui.py` | Zero-dependency local HTTP server for `docs/human_audit/annotator.html` that strictly whitelists blinded CSVs (`403` on key files, `404` fallback on clean clone) and pairs with `scripts/score_human_audit.py`. |

---

## 3. Offline Verification & Reproduction Workflows (Zero API Keys, \$0 Cost)

### 3.1 Lint & Full Unit / Regression Test Suite (`65` Tests)
```bash
pip install -e ".[dev]"
ruff check cora scripts tests
pytest -q
```
Expected runtime: ~3–4 minutes on a laptop CPU (no GPU or network required).

### 3.2 Regenerate All 9 Publication Figures Offline (~5 Seconds)
```bash
python scripts/generate_release_figures.py
```
Reads only permitted non-text aggregate numeric CSVs from `published_tables/` and writes deterministic outputs to `docs/figures/*.png` (300 DPI), `docs/figures/svg/*.svg`, and `docs/figures/pdf/*.pdf`.

### 3.3 Full Offline End-to-End Pipeline (`configs/smoke.yaml`, ~90 Seconds)
```bash
python scripts/run_all.py --config configs/smoke.yaml --skip-tests --jobs 2
```
Runs synthetic prices, synthetic news, all 7 corruption families, mock & lexicon agents, H0–H5 analysis, tables, figures, and `findings_final.json` under `results/smoke/` with zero HTTP requests.

### 3.4 Offline HTTP Stack Dress Rehearsal (`configs/rehearsal.yaml`)
Tests real `OpenAICompatAgent` HTTP transport, SQLite singleflight caching, and concurrent workers against the local mock server:
```bash
python scripts/fake_openai_server.py --port 8765 &
SERVER_PID=$!
sleep 1
FAKE_KEY_A=test-a FAKE_KEY_B=test-b FAKE_BASE_URL=http://127.0.0.1:8765/v1 \
  python scripts/run_all.py --config configs/rehearsal.yaml --skip-tests --jobs 2
kill $SERVER_PID
```

### 3.5 Local Blinded Human-Audit Tooling
```bash
python scripts/launch_human_audit_ui.py
```
Opens a standalone browser annotator (`docs/human_audit/annotator.html`). On a clean public clone (where FNSPID-derived audit CSVs are excluded under CC BY-NC-4.0), use the built-in **Load CSV** button to annotate local blinded sheets and score agreement with `scripts/score_human_audit.py`.

---

## 4. Hardware Requirements & Optional Live-Run Costs

- **Offline reproduction (tests, figures, `smoke.yaml`, `rehearsal.yaml`):** Standard multi-core CPU (`>= 4 GB RAM`), Python `3.10–3.12`, no GPU required, **\$0.00 API cost**.
- **Optional live LLM campaigns (`configs/final.yaml`):** Requires third-party API keys in `.env` (see `.env.example`) and local FNSPID preparation via `scripts/prepare_news.py` (under CC BY-NC-4.0). Historical Oct 2026 execution (`588,458` main LLM calls) totaled **~\$47.15**; Strategy B supplementary validation (`EXP-S1`–`EXP-S3`, `11,887` fresh calls with cache reuse) totaled **\$0.85**. See [COST_AND_TIME.md](COST_AND_TIME.md) for per-model estimates and pre-dispatch budget guards.
