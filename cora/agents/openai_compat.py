"""Any OpenAI-compatible chat endpoint: OpenAI, DeepSeek, OpenRouter, Anthropic's OpenAI-compatible endpoint,
or a local Ollama / vLLM server. Supports verbal, logprob and self-consistency elicitation and reasoning models."""

from __future__ import annotations

import os
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from cora.agents.base import Agent, Prediction, ResponseCache, aggregate, parse_prediction, prob_from_top_logprobs, system_prompt
from cora.utils import get_logger

log = get_logger()


class RateLimiter:
    """Thread-safe minimum-interval limiter; one instance per API key so agents sharing a key share the cap."""

    _registry: dict[str, RateLimiter] = {}
    _reg_lock = threading.Lock()

    MIN_RPM = 30
    COOLDOWN_S = 2.0

    def __init__(self, rpm: int):
        self.base_interval = self.interval = 60.0 / rpm
        self.next_t = 0.0
        self.last_penalty = -1e9
        self.lock = threading.Lock()

    @classmethod
    def for_key(cls, key: str, rpm: int | None) -> RateLimiter | None:
        if not rpm:
            return None
        with cls._reg_lock:
            lim = cls._registry.get(key)
            if lim is None or abs(lim.base_interval - 60.0 / rpm) > 1e-9:
                lim = cls._registry[key] = cls(rpm)
            return lim

    def acquire(self) -> None:
        with self.lock:
            now = time.monotonic()
            wait = self.next_t - now
            self.next_t = max(now, self.next_t) + self.interval
        if wait > 0:
            time.sleep(wait)

    def penalize(self) -> None:
        """Slow down by 1.3x after a 429, at most once per cooldown window (a burst of concurrent 429s counts once)."""
        with self.lock:
            now = time.monotonic()
            if now - self.last_penalty < self.COOLDOWN_S:
                return
            self.last_penalty = now
            self.interval = min(self.interval * 1.3, 60.0 / self.MIN_RPM)

    def reward(self) -> None:
        """Recover toward the configured rate after each success (sporadic 429s do not ratchet the rate down)."""
        with self.lock:
            self.interval = max(self.base_interval, self.interval * 0.98)


def api_key_present(cfg: Any) -> bool:
    return bool(os.environ.get(cfg.api_key_env or "OPENAI_API_KEY"))


_QUOTA_TOKENS = (
    "insufficient_quota",
    "credit_balance_exhausted",
    "current quota",
    "insufficient balance",
    "out of credits",
    "credit balance",
    "payment required",
    "billing",
    "402",
)


class OpenAICompatAgent(Agent):
    uses_api = True

    def __init__(self, cfg, cache: ResponseCache, seed: int = 0) -> None:  # noqa: ANN001
        super().__init__()
        from openai import OpenAI

        self.cfg, self.cache, self.name, self.seed = cfg, cache, cfg.name, seed
        key_env = cfg.api_key_env or "OPENAI_API_KEY"
        api_key = os.environ.get(key_env)
        if not api_key:
            raise RuntimeError(f"Environment variable {key_env} is not set (see .env.example)")
        base_url = os.environ.get(cfg.base_url_env) if cfg.base_url_env else None
        self.base_url = base_url or ""
        self.client = OpenAI(api_key=api_key, base_url=base_url, timeout=120, max_retries=0)
        self.system = system_prompt(cfg.prompt_variant, cfg.elicitation)
        self.limiter = RateLimiter.for_key(key_env, cfg.rpm_limit or 3000)
        self.quota_error = False
        self.permanent_errors = 0  # model missing/retired, bad request: retrying cannot help
        self.auth_error = False
        self._state_lock = threading.Lock()

    # ------------------------------------------------------------------ low level
    def _request(self, system: str, prompt: str, k: int, logprob: bool, json_mode: bool, temperature: float,
                 max_tokens: int) -> dict:
        cfg = self.cfg
        key = ResponseCache.key(self.base_url, cfg.token_param, cfg.model, cfg.reasoning, cfg.reasoning_effort,
                                temperature, max_tokens, logprob, json_mode, cfg.extra_body, k, system, prompt)
        while True:
            hit = self.cache.get(key)
            if hit is not None:
                self.usage.add(True, hit.get("in", 0), hit.get("out", 0))
                return hit
            if self.quota_error or self.auth_error:
                self.usage.add(False, failed=True, quota=self.quota_error)
                err = "OUT_OF_CREDITS" if self.quota_error else "AUTH_ERROR"
                return {"text": "", "top": None, "in": 0, "out": 0, "error": err, "status": err.lower()}
            is_leader, ev = self.cache.acquire_flight(key)
            if is_leader:
                break
            ev.wait()
        try:
            # Re-check cache after acquiring singleflight leadership
            hit = self.cache.get(key)
            if hit is not None:
                self.usage.add(True, hit.get("in", 0), hit.get("out", 0))
                return hit
            kwargs: dict[str, Any] = {"model": cfg.model,
                                      "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
                                      cfg.token_param: max_tokens}
            if not cfg.reasoning:
                kwargs["temperature"] = temperature
            if cfg.reasoning_effort:
                kwargs["reasoning_effort"] = cfg.reasoning_effort
            if json_mode:
                kwargs["response_format"] = {"type": "json_object"}
            if logprob:
                kwargs.update(logprobs=True, top_logprobs=20)
            if cfg.extra_body:
                kwargs["extra_body"] = cfg.extra_body
            delay = 2.0
            for attempt in range(8):
                try:
                    if self.limiter is not None:
                        self.limiter.acquire()
                    resp = self.client.chat.completions.create(**kwargs)
                    ch = resp.choices[0]
                    top = None
                    if logprob and getattr(ch, "logprobs", None) and ch.logprobs.content:
                        top = [[t.token, t.logprob] for t in ch.logprobs.content[0].top_logprobs]
                    u = getattr(resp, "usage", None)
                    out = {"text": ch.message.content or "", "top": top,
                           "in": getattr(u, "prompt_tokens", 0) or 0, "out": getattr(u, "completion_tokens", 0) or 0}
                    self.cache.put(key, out)
                    self.usage.add(False, out["in"], out["out"])
                    if self.limiter is not None:
                        self.limiter.reward()
                    return out
                except Exception as e:  # rate limits, timeouts, transient 5xx
                    msg = str(e)
                    low = msg.lower()
                    quota = any(t in low for t in _QUOTA_TOKENS)
                    if quota:
                        with self._state_lock:
                            self.quota_error = True
                    if self.limiter is not None and not quota and ("429" in msg or "rate" in low):
                        self.limiter.penalize()
                    # Quota/balance errors (e.g. DeepSeek 402 invalid_request_error or OpenAI 429 credit_balance_exhausted)
                    # are top-up-able, NOT permanent bad-model/bad-request errors.
                    permanent = (not quota) and (
                        "invalid_request" in low or "400" in msg[:40] or "404" in msg[:40] or "not exist" in low
                        or "not found" in low or "401" in msg[:40] or "invalid api key" in low
                        or "authentication" in low
                    )
                    if "401" in msg[:40] or "invalid api key" in low or "authentication" in low:
                        with self._state_lock:
                            self.auth_error = True
                    if quota and attempt >= 2:
                        log.warning("[%s] out of credits / quota exhausted: %s", self.name, msg[:300])
                        self.usage.add(False, failed=True, quota=True)
                        return {"text": "", "top": None, "in": 0, "out": 0, "error": "OUT_OF_CREDITS",
                                "status": "quota_exhausted"}
                    if attempt == 7 or permanent:
                        if permanent:
                            with self._state_lock:
                                self.permanent_errors += 1
                        log.warning("[%s] call failed permanently: %s", self.name, msg[:300])
                        self.usage.add(False, failed=True)
                        return {"text": "", "top": None, "in": 0, "out": 0, "error": msg[:300],
                                "status": "provider_error"}
                    time.sleep(delay + random.random())
                    delay = min(delay * 2, 90)
            return {"text": "", "top": None, "in": 0, "out": 0, "status": "provider_error"}
        finally:
            self.cache.release_flight(key)

    def _map(self, fn, jobs: list) -> list:  # noqa: ANN001
        results: list = [None] * len(jobs)

        def work(i: int) -> None:
            results[i] = fn(jobs[i])

        done = 0
        with ThreadPoolExecutor(max_workers=self.cfg.max_workers) as ex:
            for _ in ex.map(work, range(len(jobs))):
                done += 1
                if done % 1000 == 0:
                    log.info("[%s] %d / %d calls (%s)", self.name, done, len(jobs), self.usage.as_dict())
        return results

    # ------------------------------------------------------------------ public
    def predict_many(self, prompts: list[str]) -> list[Prediction]:
        cfg = self.cfg
        if cfg.elicitation == "logprob":
            outs = self._map(lambda p: self._request(self.system, p, 0, True, False, 0.0, 1 if not cfg.reasoning else cfg.max_tokens),
                             prompts)
            return [prob_from_top_logprobs(o.get("top")) for o in outs]
        n = cfg.n_samples
        temp = cfg.temperature if cfg.elicitation != "consistency" else max(cfg.temperature, 0.7)
        jobs = [(i, k) for i in range(len(prompts)) for k in range(n)]
        outs = self._map(lambda j: self._request(self.system, prompts[j[0]], j[1] + 1000 * self.seed * int(n > 1),
                                                 False, cfg.json_mode, temp, cfg.max_tokens), jobs)
        parsed = [parse_prediction(o["text"]) for o in outs]
        return [aggregate(parsed[i * n:(i + 1) * n]) for i in range(len(prompts))]

    def ask_json_many(self, system: str, prompts: list[str], task: str) -> list[dict | None]:
        from cora.agents.base import extract_json

        outs = self._map(lambda p: self._request(system, p, 0, False, self.cfg.json_mode, 0.0, max(200, self.cfg.max_tokens)),
                         prompts)
        return [extract_json(o["text"]) for o in outs]
