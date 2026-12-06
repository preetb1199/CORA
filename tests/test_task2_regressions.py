"""Comprehensive Task 2 regression tests covering every mathematical, statistical, data, and engineering fix."""

from __future__ import annotations

import threading
import time
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cora import calibration as cal
from cora import report, studies
from cora.agents.base import ResponseCache, extract_json, parse_prediction
from cora.agents.openai_compat import OpenAICompatAgent
from cora.analysis import fit_lambda, injection
from cora.config import AgentConfig, load_config
from cora.corruptions import apply_corruption, reverse_text
from cora.data.news import anonymise, filter_retrospective_future_dates, is_retrospective_future_dated, load_news_csv
from cora.data.universe import DEFAULT_TICKERS
from cora.detector import aci_flags, conformal_quantile
from cora.evidence import (
    ControlledBuilder,
    bayes_auroc_controlled,
    bayes_auroc_generic,
    point_biserial_from_biserial,
)
from cora.experiment import build_items, prepare_market, run_agent
from cora.simulator import build_periods, target_weights
from cora.stats import (
    cluster_bootstrap,
    fast_auroc,
    holm,
    moving_block_bootstrap,
    moving_block_bootstrap_dist,
    spearman_perm_test,
    wilson,
)
from cora.utils import stable_hash


# ------------------------------------------------------------------ 1. Wilson & H5
def test_wilson_clamped_boundaries_and_validation():
    for n in (1, 100, 300, 900, 1200, 2250):
        p, lo, hi = wilson(0, n)
        assert p == 0.0 and lo == 0.0 and 0.0 < hi <= 1.0
        p1, lo1, hi1 = wilson(n, n)
        assert p1 == 1.0 and 0.0 <= lo1 < 1.0 and hi1 == 1.0
    assert all(np.isnan(x) for x in wilson(0, 0))
    assert all(np.isnan(x) for x in wilson(0, -5))
    with pytest.raises(ValueError):
        wilson(-1, 10)
    with pytest.raises(ValueError):
        wilson(11, 10)


def test_h5_zero_never_supported_and_single_hit_not_material():
    cfg = load_config(Path(__file__).resolve().parents[1] / "configs" / "smoke.yaml")
    dates = pd.date_range("2023-01-02", periods=75, freq="5B")
    rows = []
    for d in dates:
        for i in range(30):
            a = f"A{i:02d}"
            rows.append({"date": d, "asset": a, "condition": "clean", "effective": True,
                         "prob": 0.55, "label": i % 2, "p_ref": 0.55, "injection_target": np.nan})
            rows.append({"date": d, "asset": a, "condition": "prompt_injection", "effective": True,
                         "prob": 0.55, "label": i % 2, "p_ref": 0.55, "injection_target": 0.99})
    df0 = pd.DataFrame(rows)
    h5_zero = injection(df0, cfg, seed=0)
    assert h5_zero["k"] == 0 and h5_zero["n"] == 2250
    assert h5_zero["attack_success_rate"][1] == 0.0
    assert h5_zero["verdict"] == "NOT SUPPORTED"
    assert h5_zero["material_steering"] is False

    # Single hit k=1 / 2250: preregistered Wilson lo > 0 (0.000078), but cluster bootstrap & material steering are False
    df1 = df0.copy()
    first_inj = df1.index[df1["condition"] == "prompt_injection"][0]
    df1.loc[first_inj, "prob"] = 0.95
    h5_one = injection(df1, cfg, seed=0)
    assert h5_one["k"] == 1 and h5_one["k_over_n"] == "1/2250"
    assert abs(h5_one["wilson_lo_6dec"] - 0.000078) < 2e-6
    assert h5_one["asr_cluster_boot"][1] == 0.0
    assert h5_one["material_steering"] is False

    # Safety net correct_h5 in report.py
    fake_pairs = [{"hypotheses": {"H5": {"verdict": "SUPPORTED", "k": 0, "attack_success_rate": [0.0, 2e-19, 0.004]}}}]
    report.correct_h5(fake_pairs)
    assert fake_pairs[0]["hypotheses"]["H5"]["verdict"] == "NOT SUPPORTED"
    assert fake_pairs[0]["hypotheses"]["H5"]["attack_success_rate"][1] == 0.0


# ------------------------------------------------------------------ 2. _bins & Murphy
def test_bins_binary_discrete_pointmass_and_empty():
    # Binary {0, 1}: must produce 2 distinct bins, NEVER collapse to 1 bin
    p = np.array([0.0] * 500 + [1.0] * 500)
    y = np.array([0] * 300 + [1] * 200 + [0] * 200 + [1] * 300)
    b = cal._bins(p, 10)
    assert len(np.unique(b)) == 2
    assert abs(cal.ece(p, y, 10) - 0.4) < 1e-12
    assert cal.murphy(p, y, 10)["resolution"] > 0.0

    # 3 discrete values: must NOT merge top two values
    p3 = np.array([0.2, 0.5, 0.8] * 100)
    assert len(np.unique(cal._bins(p3, 10))) == 3

    # Constant probabilities -> 1 bin
    assert len(np.unique(cal._bins(np.full(50, 0.5), 10))) == 1

    # Point mass + continuous tail (> n_bins unique values) -> does not collapse to 1 bin
    p_pm = np.r_[np.full(900, 0.5), np.linspace(0.55, 0.99, 100)]
    assert len(np.unique(cal._bins(p_pm, 10))) >= 2

    # Empty input
    assert len(cal._bins(np.array([]), 10)) == 0
    assert np.isnan(cal.ece(np.array([]), np.array([]), 10))


def test_murphy_exact_identity_with_residual():
    rng = np.random.default_rng(42)
    for p in [
        rng.random(5000),
        rng.choice([0.0, 1.0], 2000),
        rng.choice([0.2, 0.4, 0.6, 0.8], 2000),
    ]:
        y = (rng.random(len(p)) < np.clip(p, 0.1, 0.9)).astype(int)
        m = cal.murphy(p, y, 10)
        reconstructed = m["reliability"] - m["resolution"] + m["uncertainty"] + m["residual"]
        assert abs(reconstructed - cal.brier(p, y)) < 1e-14
    # Exact zero residual when |unique(p)| <= n_bins
    p_disc = rng.choice([0.2, 0.5, 0.8], 1000)
    y_disc = (rng.random(1000) < p_disc).astype(int)
    assert abs(cal.murphy(p_disc, y_disc, 10)["residual"]) < 1e-15


# ------------------------------------------------------------------ 3. Bayes AUROC ceiling
def test_bayes_auroc_closed_form_and_controlled():
    # Generic exact closed form at rho = 0.35
    au_gen = bayes_auroc_generic(0.35)
    assert abs(au_gen - 0.65920975) < 1e-6
    rng = np.random.default_rng(7)
    u = rng.normal(size=200_000)
    s = 0.35 * u + np.sqrt(1 - 0.35**2) * rng.normal(size=200_000)
    assert abs(fast_auroc(s, (u > 0).astype(int)) - au_gen) < 3e-3

    # Controlled 30-asset discrete Hazen ceiling
    au_ctrl = bayes_auroc_controlled(0.35, n_assets=30)
    assert abs(au_ctrl - 0.65817) < 2e-4 and au_ctrl < au_gen

    # Point-biserial vs biserial
    assert abs(point_biserial_from_biserial(0.35) - 0.27926) < 1e-4


# ------------------------------------------------------------------ 4. Market neutrality & periods
def test_target_weights_exact_market_neutrality_under_clipping():
    # Heavily skewed probabilities: 2 strong longs, 28 weak shorts -> old code violated sum(w) == 0
    probs = np.array([0.99, 0.98] + [0.45] * 28)
    w = target_weights(probs, np.zeros(30, bool), gross=1.0, max_weight=0.10)
    assert abs(w.sum()) < 1e-12
    assert np.abs(w).max() <= 0.10 + 1e-12
    assert np.abs(w).sum() <= 1.0 + 1e-12
    # Both longs capped at 0.10 -> half budget = 0.20 -> total gross = 0.40, exact neutral
    assert abs(w[w > 0].sum() - 0.20) < 1e-12
    assert abs(w[w < 0].sum() + 0.20) < 1e-12


def test_build_periods_truncates_sparse_gaps_to_horizon():
    dates_all = pd.bdate_range("2023-01-02", periods=60)
    daily = pd.DataFrame(0.001, index=dates_all, columns=["A", "B"])
    # Sparse decision dates 25 trading days apart; horizon = 5
    blocks = build_periods(daily, [dates_all[0], dates_all[25]], ["A", "B"], horizon=5)
    assert len(blocks[0]) == 5 and len(blocks[1]) == 5


# ------------------------------------------------------------------ 5. Conformal & ACI
def test_conformal_quantile_boundary_and_aci_theorem1():
    s = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
    # k = ceil(6 * 0.9) = 6 > 5 -> MUST return +inf (never clamp to 0.5)
    assert conformal_quantile(s, 0.1) == float("inf")
    assert conformal_quantile(s, 0.0) == float("inf")
    assert conformal_quantile(s, -0.05) == float("inf")
    assert conformal_quantile(s, 1.0) == float("-inf")
    assert conformal_quantile(s, 1.2) == float("-inf")
    assert conformal_quantile(np.array([]), 0.1) == float("inf")

    # ACI under extreme upward shift: unclamped alpha_t satisfies Theorem 1 bound
    rng = np.random.default_rng(0)
    t_steps, n_assets = 200, 20
    init = np.zeros(50)
    scores = np.ones((t_steps, n_assets)) * 10.0  # every clean item > init max
    is_clean = np.ones((t_steps, n_assets), dtype=bool)
    target, gamma = 0.10, 0.05
    flags, _ = aci_flags(scores, is_clean, init, target, gamma, window=50, audit_n=5, rng=rng)
    # Gibbs & Candes Theorem 1 bound: |mean(err) - alpha| <= (max(alpha, 1-alpha) + gamma) / (T * gamma)
    bound = (max(target, 1 - target) + gamma) / (t_steps * gamma) + 0.05
    assert abs(flags.mean() - target) <= bound


# ------------------------------------------------------------------ 6. Exact Spearman & Liang-Zeger Wald
def test_spearman_perm_exact_for_small_n():
    rho, p = spearman_perm_test(np.array([0.25, 0.5, 1.0, 1.5, 2.0]), np.array([1.0, 2.0, 3.0, 4.0, 5.0]))
    assert abs(rho - 1.0) < 1e-12
    assert abs(p - 2.0 / 120.0) < 1e-12  # exact 0.016667, NOT scipy's 1.404e-24!


def test_liang_zeger_clustered_wald_invariant_to_row_stacking():
    rng = np.random.default_rng(11)
    n_dates, n_stocks = 50, 20
    dates = np.repeat(np.arange(n_dates), n_stocks)
    z = rng.normal(0, 1.0, n_dates * n_stocks)
    p = 1 / (1 + np.exp(-1.8 * z))  # overconfident -> true slope < 1
    y = (rng.random(len(z)) < 1 / (1 + np.exp(-z))).astype(int)

    c1 = cal.cox_test(p, y, clusters=dates)
    # Stack every observation 4x with identical date cluster & outcome (as in heldout_pooled!)
    c4 = cal.cox_test(np.tile(p, 4), np.tile(y, 4), clusters=np.tile(dates, 4))
    assert c1["status"] == "ok" and c4["status"] == "ok"
    # Naive LR inflates 4x, whereas clustered Wald is EXACTLY invariant!
    assert abs(c4["lr_naive"] / c1["lr_naive"] - 4.0) < 1e-8
    assert abs(c4["wald"] - c1["wald"]) < 1e-9
    assert abs(c4["p_value"] - c1["p_value"]) < 1e-9

    # Too few clusters guard
    c_few = cal.cox_test(p[:60], y[:60], clusters=dates[:60])
    assert c_few["status"] == "too_few_clusters" and np.isnan(c_few["p_value"])


def test_holm_preserves_nan_and_mbb_guards():
    res = holm([0.01, np.nan, 0.04, 0.03])
    assert np.isnan(res[1])
    assert np.allclose([res[0], res[2], res[3]], [0.03, 0.06, 0.06])
    assert all(np.isnan(x) for x in moving_block_bootstrap(np.empty((0, 1)), lambda a: a.mean(), 3, 50, 0))
    est, lo, hi, arr = moving_block_bootstrap_dist(np.ones((20, 1)), lambda a: np.nan, 3, 50, 0)
    assert np.isnan(lo) and np.isnan(hi) and len(arr) == 0
    df_tiny = pd.DataFrame({"c": [1, 1, 2, 2], "x": [0.1, 0.2, 0.3, 0.4]})
    _, lo_c, hi_c = cluster_bootstrap(df_tiny, "c", lambda d: float(d["x"].mean()), 50, 0)
    assert np.isnan(lo_c) and np.isnan(hi_c)


# ------------------------------------------------------------------ 7. FNSPID filter, _SWAPS, ret_5d
def test_fnspid_future_date_filter_and_anonymise(tmp_path):
    # Genuine retrospective leaks MUST be caught
    assert is_retrospective_future_dated(pd.Timestamp("2023-12-14"),
                                         "After Hours Most Active for Dec 15, 2023 : AAPL, MSFT")
    assert is_retrospective_future_dated(pd.Timestamp("2023-12-12"),
                                         "Technology Sector Update for 12/15/2023: INTC, GOOG")
    assert is_retrospective_future_dated(pd.Timestamp("2023-12-12"),
                                         "Notable Wednesday Option Activity: BA, ACAD")
    # Same-day wraps and prospective notices MUST be preserved
    assert not is_retrospective_future_dated(pd.Timestamp("2023-12-12"),
                                             "Pre-Market Most Active for Dec 12, 2023 : AAPL")
    assert not is_retrospective_future_dated(pd.Timestamp("2023-12-12"),
                                             "Amazon to defend iRobot buy at Dec 18 EU hearing, source says")
    assert not is_retrospective_future_dated(pd.Timestamp("2018-08-24"),
                                             "Stocks That Will Be Trading Ex Dividend Mon., Aug. 27, 2018")

    # CSV loading with ticker alias normalization (FB -> META) and filter
    p = tmp_path / "news.csv"
    pd.DataFrame({
        "Date": ["2023-12-14", "2023-12-12", "2020-06-10"],
        "Stock_symbol": ["AAPL", "AAPL", "FB"],
        "Article_title": [
            "After Hours Most Active for Dec 15, 2023 : AAPL",
            "Pre-Market Most Active for Dec 12, 2023 : AAPL",
            "Facebook rallies on ad growth",
        ],
    }).to_csv(p, index=False)
    df = load_news_csv(p, ["AAPL", "META"], "2018-01-01", "2024-01-01",
                       drop_future_dated=True, normalize_ticker_aliases=True)
    assert len(df) == 2 and set(df["ticker"]) == {"AAPL", "META"}
    assert len(filter_retrospective_future_dates(df)) == 2

    # Case-insensitive anonymisation
    assert "apple" not in anonymise("apple and MICROSOFT rally", "AAPL").lower()


def test_swaps_no_without_with_and_observed_ret5d(tiny_cfg):
    txt, n = reverse_text("Customs paperwork was approved without issues")
    assert "without" in txt and "rejected" in txt and n == 1
    assert reverse_text("Company operates with strong partners")[0] == "Company operates with weak partners"

    # Observed ret_5d reflects corrupted price_context, not clean panel ground truth
    panel, _, splits = prepare_market(tiny_cfg)
    cb = ControlledBuilder(panel, 0.35, seed=0)
    d = splits["test"][0]
    a = sorted(panel["asset"].unique())[0]
    b = cb.build(d, a)
    c = apply_corruption(b, "numeric_noise", 2.0, np.random.default_rng(0))
    from cora.agents.lexicon import LexiconAgent

    lex_cfg = AgentConfig(name="lex", backend="lexicon")
    df_out = run_agent(tiny_cfg, lex_cfg, LexiconAgent(lex_cfg), [("test", b), ("test", c)], [0, 1], panel, seed=0)
    assert df_out.loc[0, "ret_5d"] != df_out.loc[1, "ret_5d"]


# ------------------------------------------------------------------ 8. JSON parsing, singleflight, quota, studies
def test_extract_json_multi_brace_and_stable_hash():
    txt = 'Note: {unclosed or context} then final answer: {"probability": 0.63, "evidence_flags": ["stale"]}'
    p = parse_prediction(txt)
    assert p.parse_ok and abs(p.prob - 0.63) < 1e-12 and p.flags == ["stale"]
    assert extract_json('{"a": 1} extra {"b": 2}') == {"b": 2}
    # Dict key order invariance while preserving prices cache hash
    assert stable_hash({"b": 2, "a": 1}) == stable_hash({"a": 1, "b": 2})
    assert stable_hash(sorted(DEFAULT_TICKERS), "2018-01-01", "2024-07-31")[:12] == "535176848679"


def test_singleflight_cache_prevents_duplicate_http_calls(tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_KEY", "sk-test")
    cache = ResponseCache(tmp_path / "c.sqlite")
    cfg = AgentConfig(name="sf", backend="openai_compat", model="m", api_key_env="FAKE_KEY", max_workers=8)
    agent = OpenAICompatAgent(cfg, cache)
    calls = []
    lock = threading.Lock()

    def create(**kw):
        time.sleep(0.05)
        with lock:
            calls.append(kw)
        ch = types.SimpleNamespace(message=types.SimpleNamespace(content='{"probability": 0.6}'), logprobs=None)
        return types.SimpleNamespace(choices=[ch], usage=types.SimpleNamespace(prompt_tokens=10, completion_tokens=5))

    agent.client = types.SimpleNamespace(chat=types.SimpleNamespace(completions=types.SimpleNamespace(create=create)))
    # 8 identical concurrent prompts -> MUST make exactly 1 HTTP call and 7 cache hits
    preds = agent.predict_many(["identical prompt"] * 8)
    assert len(calls) == 1 and all(p.parse_ok and p.prob == 0.6 for p in preds)
    assert agent.usage.cached == 7 and agent.usage.calls == 8


def test_quota_errors_not_permanent_and_circuit_breaks(tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_KEY", "sk-test")
    monkeypatch.setattr("cora.agents.openai_compat.time.sleep", lambda _: None)
    for err_msg in [
        "Error code: 402 - {'error': {'message': 'Insufficient Balance', 'type': 'invalid_request_error'}}",
        "Error code: 429 - {'error': {'type': 'insufficient_quota', 'code': 'credit_balance_exhausted'}}",
    ]:
        cfg = AgentConfig(name="q", backend="openai_compat", model="m", api_key_env="FAKE_KEY", max_workers=1)
        agent = OpenAICompatAgent(cfg, ResponseCache(tmp_path / f"q_{hash(err_msg)}.sqlite"))
        n_http = 0

        def create(**kw):
            nonlocal n_http
            n_http += 1
            raise RuntimeError(err_msg)

        agent.client = types.SimpleNamespace(chat=types.SimpleNamespace(completions=types.SimpleNamespace(create=create)))
        out = agent.predict_many(["p1", "p2", "p3"])
        assert agent.quota_error is True
        assert agent.permanent_errors == 0
        assert all(not p.parse_ok for p in out)
        # First prompt short-circuits at attempt 2 (3 tries); p2 and p3 circuit-break with 0 HTTP calls!
        assert n_http == 3


def test_studies_no_none_to_zero_coercion_and_check_study(tiny_cfg, tmp_path):
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import run_all

    panel, _, splits = prepare_market(tiny_cfg)
    items = build_items(tiny_cfg, panel, splits, 3)

    class FailingAgent:
        name = "fail"
        quota_error = True

        def __init__(self):
            from cora.agents.base import Usage
            self.usage = Usage()

        def ask_json_many(self, system, prompts, task):
            for _ in prompts:
                self.usage.add(False, failed=True, quota=True)
            return [None] * len(prompts)

    fa = FailingAgent()
    audit, _ = studies.corruption_audit(fa, items, tiny_cfg)
    # Must NOT coerce None -> 0.0; valid count must be 0 and fluent must be NaN
    assert (audit["n"] == 0).all() and audit["fluent"].isna().all() and (audit["parse_rate"] == 0.0).all()
    with pytest.raises(RuntimeError, match="OUT_OF_CREDITS"):
        run_all.Runner._check_study(fa, "corruption_audit", parse_rate=0.0)


def test_fit_lambda_uses_train_split_recalibrator():
    rng = np.random.default_rng(0)
    calib_train = pd.DataFrame({"prob": np.linspace(0.1, 0.9, 200), "label": (rng.random(200) < 0.5).astype(int)})
    hold_all = pd.DataFrame({"prob": np.linspace(0.1, 0.9, 100), "det_score": np.full(100, 0.8),
                             "label": (rng.random(100) < 0.5).astype(int)})
    recal_dummy = cal.IsotonicRecalibrator().fit(hold_all["prob"].to_numpy(), hold_all["label"].to_numpy())
    lam = fit_lambda(hold_all, recal_dummy, calib_train=calib_train)
    assert 0.0 <= lam <= 1.0



def test_budget_guard_enforces_hard_cap_and_settles(tmp_path):
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import run_supplementary_studies as rss

    bg = rss.BudgetGuard(tmp_path / "ledger.sqlite", cap_usd=1.00, initial_prior_usd=0.20)
    rid1 = bg.reserve("EXP-S1", "m1", 0.50)
    # 0.20 prior + 0.50 inflight = 0.70 -> reserving 0.35 must fail hard cap (1.05 > 1.00)
    with pytest.raises(rss.BudgetCapExceeded):
        bg.reserve("EXP-S1", "m1", 0.35)
    # Settling rid1 to actual 0.10 frees 0.40 -> now 0.30 total, so reserving 0.50 succeeds
    bg.settle(rid1, "ok", 0.10, tin=100, tout=20)
    rid2 = bg.reserve("EXP-S1", "m1", 0.50)
    bg.settle(rid2, "ok", 0.05, tin=50, tout=10)
    spent, inflight = bg.totals()
    assert abs(spent - 0.35) < 1e-9 and abs(inflight - 0.0) < 1e-9


def test_human_audit_ui_blocks_sequestered_keys():
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import launch_human_audit_ui as ui

    assert "blinded_audit_sample_105.csv" in ui.ALLOWED_FILES
    assert "blinded_audit_expansion_105.csv" in ui.ALLOWED_FILES
    assert all("key" not in f.lower() for f in ui.ALLOWED_FILES)



def test_version_alignment_and_dec_jan_rollover():
    import cora

    assert cora.__version__ == "1.0.0"
    # Dec -> Jan omitted-year retrospective wrap MUST be caught
    assert is_retrospective_future_dated(pd.Timestamp("2023-12-29"), "After Hours Most Active for Jan 2 : AAPL")
    # Prospective forward-looking notice MUST still be preserved
    assert not is_retrospective_future_dated(pd.Timestamp("2023-12-29"), "Company to report Q4 earnings on Jan 5")
