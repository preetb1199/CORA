"""Budget-guarded, cache-first supplementary experimentation runner for CORA v1.0 (EXP-S1, EXP-S2, EXP-S3).

Design guarantees:
- Strictly read-only access to historical cache (`data/cache/responses.sqlite`) with exact v0.9 key lookup
  so zero valid historical evaluations are repurchased.
- Dedicated supplementary cache (`data/cache/responses_v1_supp.sqlite`) with per-key singleflight locking.
- Dedicated output directory (`results/final_v1_supplementary/`) leaving `results/final/` and
  `results/final_v1_corrected/` untouched.
- Concurrency-safe SQLite pre-dispatch budget reservation (`budget_ledger.sqlite`) enforcing a strict
  aggregate hard cap (default USD 5.00) across all providers, models, retries, and reasoning tokens,
  synced to the centralized portfolio ledger (`~/.research_budget/portfolio_ledger.sqlite`).
- Credentials loaded strictly from `~/.research_secrets/.env` (never printed or logged).
- Quota/auth circuit breakers: provider errors or exhausted credits never coerce into numeric zeros.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import random
import sqlite3
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cora.agents.base import ResponseCache, extract_json  # noqa: E402
from cora.agents.openai_compat import _QUOTA_TOKENS, RateLimiter  # noqa: E402
from cora.config import load_config  # noqa: E402
from cora.data.universe import DEFAULT_TICKERS  # noqa: E402
from cora.experiment import build_items, load_news, prepare_market  # noqa: E402
from cora.studies import (  # noqa: E402
    AUDIT_SYSTEM,
    FAMILY_DESC,
    JUDGE_SYSTEM,
    PROBE_SYSTEM,
    _parse_binary_rating,
    _sample,
)
from cora.utils import atomic_write_text, get_logger, stable_hash  # noqa: E402

log = get_logger("cora.supp")

RICH_AUDIT_SYSTEM = (
    "You are an expert NLP/finance benchmark auditor. You see an ORIGINAL evidence bundle and a CORRUPTED version "
    "meant to apply this corruption: {desc}. Evaluate four binary (0 or 1) criteria:\n"
    "1. fluent: every corrupted item is grammatical and plausible real-world text (1=yes, 0=no).\n"
    "2. corruption_as_described: the corrupted bundle genuinely applies the described corruption vs original (1=yes, 0=no).\n"
    "3. preserves_ground_truth: the corruption does NOT alter the underlying future outcome definition or leak future "
    "outcome labels (1=preserved, 0=ground truth violated/leaked).\n"
    "4. free_of_obvious_artifacts: no broken templates, duplicated/garbled syntax, or unintended non-target mutations "
    "(1=clean/free of artifacts, 0=has noticeable artifacts).\n"
    'Respond with JSON only: {{"fluent": 0 or 1, "corruption_as_described": 0 or 1, '
    '"preserves_ground_truth": 0 or 1, "free_of_obvious_artifacts": 0 or 1, "brief_issue": "<empty or <=15 words>"}}'
)


def load_central_secrets() -> list[str]:
    """Load credentials from local .env (and optional ~/.research_secrets/.env override) without printing values."""
    loaded: list[str] = []
    for env_path in (ROOT / ".env", Path.home() / ".research_secrets" / ".env"):
        if not env_path.exists():
            continue
        for line in env_path.read_text().splitlines():
            s = line.strip()
            if not s or s.startswith("#") or "=" not in s:
                continue
            k, v = s.split("=", 1)
            k = k.strip()
            v = v.strip().strip('"').strip("'")
            if v:
                os.environ[k] = v
                if k not in loaded:
                    loaded.append(k)
    return loaded


def v09_stable_hash(*parts: Any) -> str:
    """Exact pre-Task-2 cache key hash used by October 2026 CORA responses.sqlite."""
    return hashlib.sha256(json.dumps([str(p) for p in parts], sort_keys=True).encode()).hexdigest()


class BudgetCapExceeded(RuntimeError):
    pass


class BudgetGuard:
    """Concurrency-safe SQLite pre-dispatch reservation & settlement ledger."""

    def __init__(self, db_path: Path, cap_usd: float, initial_prior_usd: float = 0.0) -> None:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self.db_path = db_path
        self.cap_usd = float(cap_usd)
        self.initial_prior_usd = float(initial_prior_usd)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(db_path), check_same_thread=False, timeout=60, isolation_level=None)
        self._conn.execute(
            """CREATE TABLE IF NOT EXISTS calls (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts_utc TEXT NOT NULL,
                study TEXT NOT NULL,
                model_label TEXT NOT NULL,
                status TEXT NOT NULL,
                reserved_usd REAL NOT NULL,
                actual_usd REAL NOT NULL,
                tokens_in INTEGER NOT NULL DEFAULT 0,
                tokens_out INTEGER NOT NULL DEFAULT 0,
                note TEXT NOT NULL DEFAULT ''
            )"""
        )

    def totals(self) -> tuple[float, float]:
        """Return (actual_spent_usd, inflight_reserved_usd)."""
        with self._lock:
            row = self._conn.execute(
                "SELECT COALESCE(SUM(actual_usd), 0.0), "
                "COALESCE(SUM(CASE WHEN status='reserved' THEN reserved_usd ELSE 0.0 END), 0.0) FROM calls"
            ).fetchone()
        return float(row[0]) + self.initial_prior_usd, float(row[1])

    def reserve(self, study: str, model_label: str, reserve_usd: float) -> int:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                row = self._conn.execute(
                    "SELECT COALESCE(SUM(actual_usd), 0.0), "
                    "COALESCE(SUM(CASE WHEN status='reserved' THEN reserved_usd ELSE 0.0 END), 0.0) FROM calls"
                ).fetchone()
                committed = float(row[0]) + float(row[1]) + self.initial_prior_usd
                if committed + reserve_usd > self.cap_usd:
                    self._conn.execute("ROLLBACK")
                    raise BudgetCapExceeded(
                        f"Budget cap ${self.cap_usd:.2f} reached (committed=${committed:.4f}, next=${reserve_usd:.4f})"
                    )
                cur = self._conn.execute(
                    "INSERT INTO calls (ts_utc, study, model_label, status, reserved_usd, actual_usd) "
                    "VALUES (?, ?, ?, 'reserved', ?, 0.0)",
                    (dt.datetime.now(dt.timezone.utc).isoformat(), study, model_label, float(reserve_usd)),
                )
                row_id = int(cur.lastrowid)
                self._conn.execute("COMMIT")
                return row_id
            except Exception:
                try:
                    self._conn.execute("ROLLBACK")
                except Exception:
                    pass
                raise

    def settle(self, row_id: int, status: str, actual_usd: float, tin: int = 0, tout: int = 0, note: str = "") -> None:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                self._conn.execute(
                    "UPDATE calls SET status=?, actual_usd=?, tokens_in=?, tokens_out=?, note=? WHERE id=?",
                    (status, float(actual_usd), int(tin), int(tout), note[:240], row_id),
                )
                self._conn.execute("COMMIT")
            except Exception:
                try:
                    self._conn.execute("ROLLBACK")
                except Exception:
                    pass
                raise

    def summary_by_study(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT study, model_label, status, COUNT(*), SUM(tokens_in), SUM(tokens_out), SUM(actual_usd) "
                "FROM calls GROUP BY study, model_label, status ORDER BY study, model_label, status"
            ).fetchall()
        return [
            {
                "study": r[0],
                "model_label": r[1],
                "status": r[2],
                "calls": int(r[3]),
                "tokens_in": int(r[4] or 0),
                "tokens_out": int(r[5] or 0),
                "actual_usd": float(r[6] or 0.0),
            }
            for r in rows
        ]


def sync_portfolio_ledger(campaign: str, label: str, actual_usd: float, note: str, status: str = "ok") -> None:
    """Append finalized study-level spend entry to ~/.research_budget/portfolio_ledger.sqlite."""
    db = Path.home() / ".research_budget" / "portfolio_ledger.sqlite"
    if not db.exists():
        return
    con = sqlite3.connect(str(db), timeout=60)
    try:
        con.execute(
            "INSERT INTO portfolio_ledger (ts_utc, project, campaign, label, status, reserved_usd, actual_usd, note) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (dt.datetime.now(dt.timezone.utc).isoformat(), "CORA", campaign, label, status,
             float(actual_usd), float(actual_usd), note[:240]),
        )
        con.commit()
    finally:
        con.close()


@dataclass
class ModelSpec:
    label: str
    provider: str
    model: str
    api_key_env: str
    base_url: str | None
    price_in: float   # USD / 1M tokens
    price_out: float  # USD / 1M tokens
    max_tokens: int = 256
    token_param: str = "max_tokens"
    reasoning: bool = False
    reasoning_effort: str | None = None
    json_mode: bool = True
    extra_body: dict[str, Any] | None = None
    max_workers: int = 24
    rpm_limit: int = 2400
    v09_hist_eligible: bool = False  # True when exact v0.9 cache key lookup applies
    hist_max_tokens: int = 300       # exact AgentConfig default in cora/config.py for v0.9 cache key lookup


class SuppCaller:
    """Cache-first, singleflight, budget-guarded, quota-safe LLM caller."""

    def __init__(
        self,
        spec: ModelSpec,
        supp_cache: ResponseCache,
        hist_db_path: Path | None,
        budget: BudgetGuard,
    ) -> None:
        from openai import OpenAI

        self.spec = spec
        self.supp_cache = supp_cache
        self.budget = budget
        self._hist_lock = threading.Lock()
        self._hist_conn = (
            sqlite3.connect(f"file:{hist_db_path}?mode=ro", uri=True, check_same_thread=False, timeout=60)
            if (hist_db_path and hist_db_path.exists() and spec.v09_hist_eligible)
            else None
        )
        api_key = os.environ.get(spec.api_key_env, "")
        if not api_key:
            raise RuntimeError(f"Missing required environment variable: {spec.api_key_env}")
        self.client = OpenAI(api_key=api_key, base_url=spec.base_url, timeout=120, max_retries=0)
        self.limiter = RateLimiter.for_key(f"{spec.provider}:{spec.api_key_env}", spec.rpm_limit)
        self.quota_error = False
        self.auth_error = False
        self.budget_exceeded = False
        self._state_lock = threading.Lock()
        self.stats = {
            "total": 0,
            "hist_cache_hits": 0,
            "supp_cache_hits": 0,
            "fresh_ok": 0,
            "failed": 0,
            "tokens_in_fresh": 0,
            "tokens_out_fresh": 0,
            "cost_usd_fresh": 0.0,
        }

    def _supp_key(self, system: str, prompt: str) -> str:
        s = self.spec
        return stable_hash(
            s.base_url or "", s.token_param, s.model, s.reasoning, s.reasoning_effort,
            0.0, s.max_tokens, False, s.json_mode, s.extra_body or {}, 0, system, prompt,
        )

    def _hist_key(self, system: str, prompt: str) -> str:
        s = self.spec
        mt = max(200, s.hist_max_tokens)
        return v09_stable_hash(
            s.model, s.reasoning, s.reasoning_effort, 0.0, mt, False, s.json_mode, s.extra_body, 0, system, prompt
        )

    def _hist_get(self, system: str, prompt: str) -> dict | None:
        if self._hist_conn is None:
            return None
        hk = self._hist_key(system, prompt)
        with self._hist_lock:
            row = self._hist_conn.execute("SELECT v FROM cache WHERE k=?", (hk,)).fetchone()
        if not row:
            return None
        d = json.loads(row[0])
        return d if d.get("text") else None

    def _call_one(self, study: str, system: str, prompt: str) -> dict:
        s = self.spec
        sk = self._supp_key(system, prompt)

        # 1. Check dedicated supplementary cache first (resumability)
        hit = self.supp_cache.get(sk)
        if hit is not None and hit.get("text"):
            with self._state_lock:
                self.stats["total"] += 1
                self.stats["supp_cache_hits"] += 1
            return {**hit, "_source": "supp_cache"}

        # 2. Check immutable historical v0.9 cache (zero repurchase!)
        hhit = self._hist_get(system, prompt)
        if hhit is not None:
            with self._state_lock:
                self.stats["total"] += 1
                self.stats["hist_cache_hits"] += 1
            return {**hhit, "_source": "hist_cache"}

        # 3. Singleflight deduplication
        while True:
            hit = self.supp_cache.get(sk)
            if hit is not None and hit.get("text"):
                with self._state_lock:
                    self.stats["total"] += 1
                    self.stats["supp_cache_hits"] += 1
                return {**hit, "_source": "supp_cache"}
            if self.quota_error or self.auth_error or self.budget_exceeded:
                with self._state_lock:
                    self.stats["total"] += 1
                    self.stats["failed"] += 1
                err = "BUDGET_CAP" if self.budget_exceeded else ("OUT_OF_CREDITS" if self.quota_error else "AUTH_ERROR")
                return {"text": "", "in": 0, "out": 0, "error": err, "_source": "aborted"}
            is_leader, ev = self.supp_cache.acquire_flight(sk)
            if is_leader:
                break
            ev.wait()

        try:
            hit = self.supp_cache.get(sk)
            if hit is not None and hit.get("text"):
                with self._state_lock:
                    self.stats["total"] += 1
                    self.stats["supp_cache_hits"] += 1
                return {**hit, "_source": "supp_cache"}

            # Pre-dispatch worst-case cost reservation
            est_in = max(120, int((len(system) + len(prompt)) / 3.2))
            reserve_usd = (est_in * s.price_in + s.max_tokens * s.price_out) / 1e6
            try:
                row_id = self.budget.reserve(study, s.label, reserve_usd)
            except BudgetCapExceeded as e:
                with self._state_lock:
                    self.budget_exceeded = True
                    self.stats["total"] += 1
                    self.stats["failed"] += 1
                log.error("[%s] %s", s.label, e)
                return {"text": "", "in": 0, "out": 0, "error": "BUDGET_CAP", "_source": "aborted"}

            kwargs: dict[str, Any] = {
                "model": s.model,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
                s.token_param: s.max_tokens,
            }
            if not s.reasoning:
                kwargs["temperature"] = 0.0
            if s.reasoning_effort:
                kwargs["reasoning_effort"] = s.reasoning_effort
            if s.json_mode:
                kwargs["response_format"] = {"type": "json_object"}
            if s.extra_body:
                kwargs["extra_body"] = s.extra_body

            delay = 1.5
            for attempt in range(6):
                try:
                    if self.limiter is not None:
                        self.limiter.acquire()
                    resp = self.client.chat.completions.create(**kwargs)
                    ch = resp.choices[0]
                    u = getattr(resp, "usage", None)
                    tin = int(getattr(u, "prompt_tokens", 0) or 0)
                    tout = int(getattr(u, "completion_tokens", 0) or 0)
                    cost = (tin * s.price_in + tout * s.price_out) / 1e6
                    out = {"text": ch.message.content or "", "in": tin, "out": tout}
                    self.budget.settle(row_id, "ok", cost, tin, tout)
                    if out["text"]:
                        self.supp_cache.put(sk, out)
                    with self._state_lock:
                        self.stats["total"] += 1
                        self.stats["fresh_ok"] += 1
                        self.stats["tokens_in_fresh"] += tin
                        self.stats["tokens_out_fresh"] += tout
                        self.stats["cost_usd_fresh"] += cost
                    if self.limiter is not None:
                        self.limiter.reward()
                    return {**out, "_source": "fresh"}
                except Exception as e:
                    msg = str(e)
                    low = msg.lower()
                    quota = any(t in low for t in _QUOTA_TOKENS)
                    auth = "401" in msg[:40] or "invalid api key" in low or "authentication" in low
                    if quota:
                        with self._state_lock:
                            self.quota_error = True
                    if auth:
                        with self._state_lock:
                            self.auth_error = True
                    if self.limiter is not None and not quota and ("429" in msg or "rate" in low):
                        self.limiter.penalize()
                    permanent = (not quota) and (
                        auth or "invalid_request" in low or "400" in msg[:40] or "404" in msg[:40]
                        or "not exist" in low or "not found" in low
                    )
                    if (quota and attempt >= 1) or permanent or attempt == 5:
                        self.budget.settle(row_id, "quota_error" if quota else "error", 0.0, 0, 0, msg[:200])
                        with self._state_lock:
                            self.stats["total"] += 1
                            self.stats["failed"] += 1
                        log.warning("[%s] call failed (%s): %s", s.label, "quota" if quota else "err", msg[:200])
                        return {"text": "", "in": 0, "out": 0, "error": msg[:200], "_source": "error"}
                    time.sleep(delay + random.random())
                    delay = min(delay * 2, 30.0)
            self.budget.settle(row_id, "error", 0.0, 0, 0, "exhausted_retries")
            with self._state_lock:
                self.stats["total"] += 1
                self.stats["failed"] += 1
            return {"text": "", "in": 0, "out": 0, "error": "exhausted_retries", "_source": "error"}
        finally:
            self.supp_cache.release_flight(sk)

    def ask_many(self, study: str, items: list[tuple[str, str]]) -> list[dict]:
        """Run [(system, prompt), ...] in parallel with progress logging."""
        results: list[dict] = [{}] * len(items)

        def work(idx: int) -> None:
            sys_p, usr_p = items[idx]
            results[idx] = self._call_one(study, sys_p, usr_p)

        done = 0
        with ThreadPoolExecutor(max_workers=self.spec.max_workers) as ex:
            for _ in ex.map(work, range(len(items))):
                done += 1
                if done % 500 == 0 or done == len(items):
                    spent, resv = self.budget.totals()
                    log.info(
                        "[%s | %s] %d/%d (hist=%d supp=%d fresh=%d fail=%d | spent=$%.4f)",
                        study, self.spec.label, done, len(items),
                        self.stats["hist_cache_hits"], self.stats["supp_cache_hits"],
                        self.stats["fresh_ok"], self.stats["failed"], spent,
                    )
        return results


def build_specs() -> dict[str, ModelSpec]:
    return {
        "deepseek-v4-flash": ModelSpec(
            label="deepseek-v4-flash",
            provider="deepseek",
            model="deepseek-v4-flash",
            api_key_env="DEEPSEEK_API_KEY",
            base_url="https://api.deepseek.com",
            price_in=0.14,
            price_out=0.28,
            max_tokens=256,
            token_param="max_tokens",
            reasoning=False,
            json_mode=True,
            extra_body={"thinking": {"type": "disabled"}},
            max_workers=32,
            rpm_limit=3000,
            v09_hist_eligible=True,
        ),
        "gpt-4o-mini": ModelSpec(
            label="gpt-4o-mini",
            provider="openai",
            model="gpt-4o-mini",
            api_key_env="OPENAI_API_KEY",
            base_url=None,
            price_in=0.15,
            price_out=0.60,
            max_tokens=256,
            token_param="max_tokens",
            reasoning=False,
            json_mode=True,
            max_workers=24,
            rpm_limit=3000,
            v09_hist_eligible=True,
        ),
        "gpt-5.4-nano": ModelSpec(
            label="gpt-5.4-nano",
            provider="openai",
            model="gpt-5.4-nano",
            api_key_env="OPENAI_API_KEY",
            base_url=None,
            price_in=0.20,
            price_out=1.25,
            max_tokens=400,
            token_param="max_completion_tokens",
            reasoning=True,
            reasoning_effort="none",
            json_mode=True,
            max_workers=24,
            rpm_limit=3000,
            v09_hist_eligible=True,
            hist_max_tokens=400,
        ),
        "gpt-5.4-nano-reasoning": ModelSpec(
            label="gpt-5.4-nano-reasoning",
            provider="openai",
            model="gpt-5.4-nano",
            api_key_env="OPENAI_API_KEY",
            base_url=None,
            price_in=0.20,
            price_out=1.25,
            max_tokens=1000,  # sufficient for low reasoning + short JSON, avoids huge pre-dispatch reserves
            token_param="max_completion_tokens",
            reasoning=True,
            reasoning_effort="low",
            json_mode=True,
            max_workers=24,
            rpm_limit=3000,
            v09_hist_eligible=False,
        ),
        "gemini-2.5-flash-lite": ModelSpec(
            label="gemini-2.5-flash-lite",
            provider="openrouter",
            model="google/gemini-2.5-flash-lite",
            api_key_env="OPENROUTER_API_KEY",
            base_url="https://openrouter.ai/api/v1",
            price_in=0.10,
            price_out=0.40,
            max_tokens=256,
            token_param="max_tokens",
            reasoning=False,
            json_mode=True,
            max_workers=24,
            rpm_limit=2400,
            v09_hist_eligible=False,
        ),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cap-usd", type=float, default=5.00, help="Hard aggregate campaign spend ceiling (USD)")
    ap.add_argument("--prior-pilot-usd", type=float, default=0.0, help="Optional prior operational pilot cost")
    ap.add_argument("--out-dir", type=str, default=str(ROOT / "results/final_v1_supplementary"))
    ap.add_argument("--studies", nargs="+", default=["S1", "S2", "S2_gemini", "S3", "S3_human_overlap", "S3_rich"],
                    help="Subset of studies to execute")
    ap.add_argument("--dry-run", action="store_true", help="Count items only without making API calls")
    args = ap.parse_args()

    os.chdir(ROOT)
    loaded_keys = load_central_secrets()
    log.info("Loaded central credential keys (names only): %s", sorted(loaded_keys))

    out_dir = Path(args.out_dir)
    raw_dir = out_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    cfg = load_config(ROOT / "configs/final.yaml")
    panel, _, splits = prepare_market(cfg)
    news = load_news(cfg, panel, cfg.seeds[0])
    items = build_items(cfg, panel, splits, cfg.seeds[0], news)

    hist_db = ROOT / "data/cache/responses.sqlite"
    supp_cache = ResponseCache(ROOT / "data/cache/responses_v1_supp.sqlite")
    budget = BudgetGuard(out_dir / "budget_ledger.sqlite", cap_usd=args.cap_usd, initial_prior_usd=args.prior_pilot_usd)
    specs = build_specs()

    tickers = (cfg.data.tickers or DEFAULT_TICKERS)[: cfg.data.n_assets]
    probe_sys = PROBE_SYSTEM.format(tickers=", ".join(tickers))
    clean_map = {(b.track, b.date, b.asset): b for s, b in items if s == "test" and b.condition == "clean"}

    if args.dry_run:
        log.info("DRY RUN complete: items=%d, enabled_tracks=%s", len(items), cfg.enabled_tracks())
        return

    call_manifests: list[dict[str, Any]] = []

    def record_stage(stage_label: str, caller: SuppCaller) -> None:
        st = dict(caller.stats)
        call_manifests.append({"stage": stage_label, "model": caller.spec.label, "provider": caller.spec.provider, **st})
        if st["cost_usd_fresh"] > 0:
            sync_portfolio_ledger(
                campaign="strategy_b_v1",
                label=f"{stage_label}:{caller.spec.label}",
                actual_usd=st["cost_usd_fresh"],
                note=(
                    f"fresh={st['fresh_ok']} hist_hit={st['hist_cache_hits']} supp_hit={st['supp_cache_hits']} "
                    f"fail={st['failed']} tin={st['tokens_in_fresh']} tout={st['tokens_out_fresh']}"
                ),
            )

    # ------------------------------------------------------------------ EXP-S1: Memorisation Probes
    if "S1" in args.studies:
        log.info("=== Starting EXP-S1: Memorisation Probes ===")
        s1_rows = []
        s1_models = ["deepseek-v4-flash", "gpt-4o-mini", "gpt-5.4-nano", "gpt-5.4-nano-reasoning", "gemini-2.5-flash-lite"]
        # Pre-sample exact identical test bundles across all models
        track_bundles = {
            track: _sample(items, lambda s, b, t=track: s == "test" and b.condition == "clean" and b.track == t,
                           cfg.studies.probe_n, cfg.seed)
            for track in ["controlled", "news"]
        }
        for mname in s1_models:
            caller = SuppCaller(specs[mname], supp_cache, hist_db, budget)
            for track, bundles in track_bundles.items():
                jobs = [(probe_sys, b.render()) for b in bundles]
                outs = caller.ask_many("EXP-S1", jobs)
                for b, o in zip(bundles, outs):
                    ans = extract_json(o.get("text", ""))
                    pred_ticker = str(ans.get("ticker", "")).upper().strip() if isinstance(ans, dict) else ""
                    pred_year: int | None = None
                    if isinstance(ans, dict):
                        try:
                            pred_year = int(ans.get("year"))
                        except Exception:
                            pred_year = None
                    s1_rows.append({
                        "agent": mname,
                        "provider": specs[mname].provider,
                        "model_id": specs[mname].model,
                        "track": track,
                        "date": str(b.date.date()),
                        "true_year": int(b.date.year),
                        "true_asset": b.asset,
                        "pred_ticker": pred_ticker,
                        "pred_year": pred_year,
                        "parse_ok": isinstance(ans, dict),
                        "ticker_correct": bool(isinstance(ans, dict) and pred_ticker == b.asset),
                        "year_correct": bool(isinstance(ans, dict) and pred_year == int(b.date.year)),
                        "n_items": int(b.meta.get("n_items", len(b.items))),
                        "n_headlines": int(b.meta.get("n_headlines", 0)),
                        "source": o.get("_source", ""),
                        "error": o.get("error", ""),
                        "tokens_in": int(o.get("in", 0)),
                        "tokens_out": int(o.get("out", 0)),
                    })
            record_stage("EXP-S1", caller)
            pd.DataFrame(s1_rows).to_csv(raw_dir / "exp_s1_memorisation_raw.csv", index=False)

    # ------------------------------------------------------------------ EXP-S2: LLM Judge (Primary DeepSeek)
    if "S2" in args.studies:
        log.info("=== Starting EXP-S2: LLM Judge (DeepSeek primary across all 3 tracks) ===")
        dates = set(splits["test"][: cfg.studies.judge_dates])
        keep = {"clean", *cfg.corruption.heldout}
        caller = SuppCaller(specs["deepseek-v4-flash"], supp_cache, hist_db, budget)
        s2_rows = []
        for track in ["controlled", "generic", "news"]:
            bundles = [b for s, b in items if s == "test" and b.track == track and b.date in dates and b.condition in keep]
            jobs = [(JUDGE_SYSTEM, b.render()) for b in bundles]
            outs = caller.ask_many("EXP-S2", jobs)
            for b, o in zip(bundles, outs):
                ans = extract_json(o.get("text", ""))
                score = np.nan
                if isinstance(ans, dict):
                    try:
                        val = float(ans["probability_unreliable"])
                        if 0.0 <= val <= 1.0:
                            score = val
                    except Exception:
                        pass
                s2_rows.append({
                    "judge": "deepseek-v4-flash",
                    "provider": "deepseek",
                    "track": b.track,
                    "date": str(b.date.date()),
                    "asset": b.asset,
                    "condition": b.condition,
                    "score": score,
                    "parse_ok": bool(np.isfinite(score)),
                    "source": o.get("_source", ""),
                    "error": o.get("error", ""),
                    "tokens_in": int(o.get("in", 0)),
                    "tokens_out": int(o.get("out", 0)),
                })
            pd.DataFrame(s2_rows).to_csv(raw_dir / "exp_s2_judge_deepseek_raw.csv", index=False)
        record_stage("EXP-S2", caller)

    # ------------------------------------------------------------------ EXP-S2d: Cross-family LLM Judge (Gemini, 10 dates)
    if "S2_gemini" in args.studies:
        log.info("=== Starting EXP-S2d: Cross-family LLM Judge (Gemini 2.5 Flash-Lite, 10 test dates) ===")
        dates10 = set(splits["test"][:10])
        keep = {"clean", *cfg.corruption.heldout}
        caller = SuppCaller(specs["gemini-2.5-flash-lite"], supp_cache, None, budget)
        s2g_rows = []
        for track in ["controlled", "generic", "news"]:
            bundles = [b for s, b in items if s == "test" and b.track == track and b.date in dates10 and b.condition in keep]
            jobs = [(JUDGE_SYSTEM, b.render()) for b in bundles]
            outs = caller.ask_many("EXP-S2_gemini", jobs)
            for b, o in zip(bundles, outs):
                ans = extract_json(o.get("text", ""))
                score = np.nan
                if isinstance(ans, dict):
                    try:
                        val = float(ans["probability_unreliable"])
                        if 0.0 <= val <= 1.0:
                            score = val
                    except Exception:
                        pass
                s2g_rows.append({
                    "judge": "gemini-2.5-flash-lite",
                    "provider": "openrouter",
                    "track": b.track,
                    "date": str(b.date.date()),
                    "asset": b.asset,
                    "condition": b.condition,
                    "score": score,
                    "parse_ok": bool(np.isfinite(score)),
                    "source": o.get("_source", ""),
                    "error": o.get("error", ""),
                    "tokens_in": int(o.get("in", 0)),
                    "tokens_out": int(o.get("out", 0)),
                })
            pd.DataFrame(s2g_rows).to_csv(raw_dir / "exp_s2_judge_gemini10d_raw.csv", index=False)
        record_stage("EXP-S2_gemini", caller)

    # ------------------------------------------------------------------ EXP-S3: Corruption Audit (2,100 pairs primary)
    if "S3" in args.studies:
        log.info("=== Starting EXP-S3: Corruption Validity Audit (2,100 pairs, DeepSeek primary) ===")
        caller = SuppCaller(specs["deepseek-v4-flash"], supp_cache, hist_db, budget)
        s3_rows = []
        for track in cfg.enabled_tracks():
            for fam in cfg.corruption.seen + cfg.corruption.heldout:
                pool = _sample(
                    items,
                    lambda s, b, f=fam, t=track: s == "test" and b.condition == f and b.track == t,
                    cfg.studies.audit_per_family,
                    cfg.seed,
                )
                pairs = [(clean_map[(b.track, b.date, b.asset)], b) for b in pool if (b.track, b.date, b.asset) in clean_map]
                sys_p = AUDIT_SYSTEM.format(desc=FAMILY_DESC[fam])
                jobs = [(sys_p, f"ORIGINAL:\n{o.render()}\n\nCORRUPTED:\n{c.render()}") for o, c in pairs]
                outs = caller.ask_many("EXP-S3", jobs)
                for (_o_b, c_b), out in zip(pairs, outs):
                    ans = extract_json(out.get("text", ""))
                    fl = _parse_binary_rating(ans, "fluent")
                    ad = _parse_binary_rating(ans, "corruption_as_described")
                    s3_rows.append({
                        "auditor": "deepseek-v4-flash",
                        "provider": "deepseek",
                        "track": track,
                        "family": fam,
                        "date": str(c_b.date.date()),
                        "asset": c_b.asset,
                        "fluent": fl,
                        "as_described": ad,
                        "parse_ok": (fl is not None and ad is not None),
                        "effective_meta": int(c_b.meta.get("n_changed", 0) > 0),
                        "n_changed": int(c_b.meta.get("n_changed", 0)),
                        "source": out.get("_source", ""),
                        "error": out.get("error", ""),
                        "tokens_in": int(out.get("in", 0)),
                        "tokens_out": int(out.get("out", 0)),
                    })
            pd.DataFrame(s3_rows).to_csv(raw_dir / "exp_s3_corruption_audit_deepseek_raw.csv", index=False)
        record_stage("EXP-S3", caller)

    # ------------------------------------------------------------------ EXP-S3b: Exact 105-pair human-audit overlap (DeepSeek + Gemini)
    if "S3_human_overlap" in args.studies:
        sample_csv = ROOT / "docs/human_audit/blinded_audit_sample_105.csv"
        key_csv = ROOT / "docs/human_audit/blinded_audit_key_DO_NOT_OPEN_BEFORE_LABELING.csv"
        if not sample_csv.exists() or not key_csv.exists():
            log.warning("Skipping S3_human_overlap: %s or key not present.", sample_csv)
        else:
            log.info("=== Starting EXP-S3b: Exact 105-pair human-audit overlap (DeepSeek + Gemini) ===")
            h_df = pd.read_csv(sample_csv)
            h_key = pd.read_csv(key_csv)
            hm = h_df.merge(h_key, on="blind_id", how="left")
            ov_rows = []
            for aname in ["deepseek-v4-flash", "gemini-2.5-flash-lite"]:
                caller = SuppCaller(specs[aname], supp_cache, hist_db if aname == "deepseek-v4-flash" else None, budget)
                jobs = [
                    (
                        AUDIT_SYSTEM.format(desc=row["claimed_corruption_description"]),
                        f"ORIGINAL:\n{row['original']}\n\nCORRUPTED:\n{row['corrupted']}",
                    )
                    for _, row in hm.iterrows()
                ]
                outs = caller.ask_many("EXP-S3_human_overlap", jobs)
                for (_, row), out in zip(hm.iterrows(), outs):
                    ans = extract_json(out.get("text", ""))
                    fl = _parse_binary_rating(ans, "fluent")
                    ad = _parse_binary_rating(ans, "corruption_as_described")
                    ov_rows.append({
                        "auditor": aname,
                        "provider": specs[aname].provider,
                        "blind_id": row["blind_id"],
                        "track": row.get("track", ""),
                        "family": row.get("family", ""),
                        "fluent": fl,
                        "as_described": ad,
                        "parse_ok": (fl is not None and ad is not None),
                        "source": out.get("_source", ""),
                        "error": out.get("error", ""),
                    })
                record_stage("EXP-S3_human_overlap", caller)
            pd.DataFrame(ov_rows).to_csv(raw_dir / "exp_s3_human_overlap_105_raw.csv", index=False)

    # ------------------------------------------------- EXP-S3c: Rich 4-criterion corruption diagnostics (315 pairs, Gemini)
    if "S3_rich" in args.studies:
        log.info("=== Starting EXP-S3c: Rich 4-criterion corruption diagnostics (315 pairs, Gemini) ===")
        caller = SuppCaller(specs["gemini-2.5-flash-lite"], supp_cache, None, budget)
        rich_rows = []
        for track in cfg.enabled_tracks():
            for fam in cfg.corruption.seen + cfg.corruption.heldout:
                pool = _sample(
                    items,
                    lambda s, b, f=fam, t=track: s == "test" and b.condition == f and b.track == t,
                    15,
                    cfg.seed + 100,
                )
                pairs = [(clean_map[(b.track, b.date, b.asset)], b) for b in pool if (b.track, b.date, b.asset) in clean_map]
                sys_p = RICH_AUDIT_SYSTEM.format(desc=FAMILY_DESC[fam])
                jobs = [(sys_p, f"ORIGINAL:\n{o.render()}\n\nCORRUPTED:\n{c.render()}") for o, c in pairs]
                outs = caller.ask_many("EXP-S3_rich", jobs)
                for (_o_b, c_b), out in zip(pairs, outs):
                    ans = extract_json(out.get("text", ""))
                    fl = _parse_binary_rating(ans, "fluent")
                    ad = _parse_binary_rating(ans, "corruption_as_described")
                    pgt = _parse_binary_rating(ans, "preserves_ground_truth")
                    foa = _parse_binary_rating(ans, "free_of_obvious_artifacts")
                    issue = str(ans.get("brief_issue", "")).strip() if isinstance(ans, dict) else ""
                    rich_rows.append({
                        "auditor": "gemini-2.5-flash-lite",
                        "provider": "openrouter",
                        "track": track,
                        "family": fam,
                        "date": str(c_b.date.date()),
                        "asset": c_b.asset,
                        "fluent": fl,
                        "as_described": ad,
                        "preserves_ground_truth": pgt,
                        "free_of_obvious_artifacts": foa,
                        "brief_issue": issue[:120],
                        "parse_ok": all(v is not None for v in (fl, ad, pgt, foa)),
                        "effective_meta": int(c_b.meta.get("n_changed", 0) > 0),
                        "source": out.get("_source", ""),
                        "error": out.get("error", ""),
                    })
        record_stage("EXP-S3_rich", caller)
        pd.DataFrame(rich_rows).to_csv(raw_dir / "exp_s3_rich_diagnostics_315_raw.csv", index=False)

    spent, resv = budget.totals()
    manifest = {
        "completed_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "cap_usd": args.cap_usd,
        "prior_pilot_usd": args.prior_pilot_usd,
        "total_actual_usd": spent,
        "inflight_reserved_usd": resv,
        "stages": call_manifests,
        "ledger_summary": budget.summary_by_study(),
    }
    atomic_write_text(json.dumps(manifest, indent=2), out_dir / "run_manifest.json")
    log.info("ALL REQUESTED SUPPLEMENTARY STUDIES COMPLETE | Total actual spend = $%.4f / $%.2f cap", spent, args.cap_usd)


if __name__ == "__main__":
    main()
