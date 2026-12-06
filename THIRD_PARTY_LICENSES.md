# Third-Party Licenses & Data Attribution — CORA v1.0

CORA's original source code (`cora/`, `scripts/`, `configs/`, `tests/`, `docs/human_audit/annotator.html`) is licensed under the **MIT License** (see [LICENSE](LICENSE)).

**The MIT License applies strictly to CORA's own source code and documentation.** It does **not** grant redistribution or commercial rights over any third-party datasets, market feeds, or model outputs referenced or generated when running live experiments.

---

## 1. Python Dependencies (Runtime & Development)

All required runtime dependencies (`requirements.txt`, pinned in `requirements-lock.txt`) and development tools (`pyproject.toml [dev]`) are released under permissive OSI-approved licenses compatible with MIT:
- `numpy`, `scipy`, `pandas`, `scikit-learn` — BSD-3-Clause
- `matplotlib` — PSF-based / Matplotlib License
- `pyyaml`, `pytest`, `ruff` — MIT
- `openai`, `yfinance`, `huggingface_hub` — Apache-2.0

---

## 2. Third-Party Datasets (NOT Redistributed in This Repository)

1. **FNSPID (Financial News and Stock Price Integration Dataset)**
   - **Citation:** Zihan Dong, Xinyu Fan, and Zhiyuan Peng (2024), *FNSPID: A Comprehensive Financial News Dataset in Time Series*, KDD 2024 (`arXiv:2402.06698`).
   - **License:** **Creative Commons Attribution-NonCommercial 4.0 International (CC BY-NC-4.0)** — strictly non-commercial, academic, and research use only; underlying news headlines remain subject to their respective publishers' copyrights.
   - **Compliance:** No raw or filtered FNSPID CSVs (`data/raw/`, `data/news/*.csv`, `docs/human_audit/*.csv`) are distributed in this repository. Researchers wishing to run the real-news track must obtain FNSPID directly from HuggingFace (`Zihan1004/FNSPID`) under CC BY-NC-4.0 and process it locally via `scripts/prepare_news.py`.

2. **Yahoo Finance Market Data (via `yfinance`)**
   - **Terms:** Yahoo Finance Terms of Service restrict data to personal, non-commercial use and forbid redistribution.
   - **Compliance:** No cached Yahoo Finance price CSVs (`data/cache/prices_*.csv`) are distributed in this repository. Offline demos and CI use deterministic synthetic price generation (`source: synthetic`).

---

## 3. Third-Party LLM Providers & Model Outputs (NOT Redistributed)

Live CORA runs and supplementary evaluations (`EXP-S1`–`EXP-S3`) query third-party model APIs governed by their respective Terms of Service:
- **OpenAI API** (`gpt-4o-mini`, `gpt-5.4-nano`) — OpenAI Terms of Use (prohibits using outputs to train competing foundation models).
- **DeepSeek API** (`deepseek-v4-flash`) — DeepSeek Terms of Service (requires appropriate AI-output disclosure).
- **OpenRouter & Google Gemini** (`google/gemini-2.5-flash-lite` via OpenRouter) — OpenRouter Terms of Service and Google Gemini API Additional Terms of Service.

**Compliance:** No raw model completions, SQLite response caches (`*.sqlite`), pickled intermediate objects (`*.pkl`), or raw per-item completion CSVs are distributed in this repository. Only non-text aggregate numeric summary tables and cryptographic verification receipts (`published_tables/`) are included.
