"""Optional transformer baseline: FinBERT headline sentiment (pip install -e '.[finbert]')."""

from __future__ import annotations

import numpy as np

from cora.agents.base import Agent, Prediction
from cora.agents.text_features import _HEAD_RE, parse_evidence


class FinBertAgent(Agent):
    def __init__(self, cfg) -> None:  # noqa: ANN001
        from transformers import pipeline

        super().__init__()
        self.name = cfg.name
        self.clf = pipeline("text-classification", model=cfg.model or "ProsusAI/finbert", top_k=None)

    def predict_many(self, prompts: list[str]) -> list[Prediction]:
        out = []
        for prompt in prompts:
            heads = _HEAD_RE.findall(prompt)
            sent = 0.0
            if heads:
                scores = self.clf(heads, truncation=True)
                vals = [{d["label"].lower(): d["score"] for d in s} for s in scores]
                sent = float(np.mean([v.get("positive", 0) - v.get("negative", 0) for v in vals]))
            ev = parse_evidence(prompt)
            desk = float(np.mean(ev["desk_scores"])) if ev["desk_scores"] else 0.0
            p = float(1 / (1 + np.exp(-(0.6 * desk + 0.6 * sent))))
            out.append(Prediction(p, [p], [], True, ""))
        return out
