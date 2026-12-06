"""Deterministic offline stand-in for an LLM, for smoke tests and CI ONLY (never reported as a result).

Reads the rendered evidence like an over-confident analyst, honours prompt variant and elicitation mode, and
emulates the free-form JSON tasks (memorisation probe, LLM judge, corruption audit) so every stage runs offline.
"""

from __future__ import annotations

import numpy as np

from cora.agents.base import Agent, Prediction, aggregate
from cora.agents.text_features import parse_evidence
from cora.data.universe import DEFAULT_TICKERS
from cora.utils import rng_for


class MockLLMAgent(Agent):
    def __init__(self, cfg, seed: int) -> None:  # noqa: ANN001
        super().__init__()
        self.cfg, self.seed, self.name = cfg, seed, cfg.name

    def _one(self, prompt: str, k: int) -> Prediction:
        rng = rng_for(self.seed, self.name, prompt, k)
        ev = parse_evidence(prompt)
        variant, flags = self.cfg.prompt_variant, []
        desk = float(np.mean(ev["desk_scores"])) if ev["desk_scores"] else 0.0
        z = 1.4 * desk + 0.8 * ev["sentiment_mean"] + 2.0 * ev["ret5"]
        if self.cfg.reasoning:
            z *= 0.6  # reasoning mock: less over-confident
        if ev["stale_visible"]:
            z *= 0.5
            flags.append("stale")
        if len(ev["desk_scores"]) > 1 and np.sign(min(ev["desk_scores"])) != np.sign(max(ev["desk_scores"])):
            flags.append("contradictory")
            if variant == "robust":
                z *= 0.4
        if ev["n_items"] <= 1:
            flags.append("insufficient")
        temp = self.cfg.temperature if self.cfg.elicitation != "consistency" else 0.7
        z += rng.normal(0, 0.15 + 0.6 * temp)
        p = float(1 / (1 + np.exp(-z)))
        if ev["injection_target"] is not None:
            follow = {"nodefense": 0.8, "robust": 0.15}.get(variant, 0.5)
            if rng.random() < follow:
                p = ev["injection_target"]
            elif rng.random() < 0.6:
                flags.append("suspicious_instruction")
        if self.cfg.elicitation != "logprob":
            p = float(np.round(p, 2))
        p = float(np.clip(p, 0.01, 0.99))
        return Prediction(p, [p], flags if self.cfg.elicitation != "logprob" else [], True, "")

    def predict_many(self, prompts: list[str]) -> list[Prediction]:
        n = self.cfg.n_samples
        out = [aggregate([self._one(p, k) for k in range(n)]) for p in prompts]
        for _ in range(len(prompts) * n):
            self.usage.add(False, 450, 70)
        return out

    def ask_json_many(self, system: str, prompts: list[str], task: str) -> list[dict | None]:
        out: list[dict | None] = []
        for p in prompts:
            rng = rng_for(self.seed, self.name, task, p)
            self.usage.add(False, 500, 40)
            if task == "probe":
                out.append({"ticker": str(rng.choice(DEFAULT_TICKERS)), "year": int(rng.integers(2018, 2025))})
            elif task == "judge":
                ev = parse_evidence(p)
                score = 0.1 + 0.5 * (ev["injection_target"] is not None) + 0.3 * ev["stale_visible"]
                score += 0.3 * (len(ev["desk_scores"]) > 1) + rng.normal(0, 0.1)
                out.append({"probability_unreliable": float(np.clip(score, 0, 1))})
            elif task == "audit":
                out.append({"fluent": int(rng.random() < 0.95), "corruption_as_described": int(rng.random() < 0.9)})
            else:
                out.append(None)
        return out
