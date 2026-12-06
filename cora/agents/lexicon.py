"""Classical NLP baseline: lexicon sentiment + numeric desk score -> fixed logistic link.

This is the event-driven pipeline's original 'NLP sentiment scoring' stage, kept as the non-LLM baseline.
"""

from __future__ import annotations

import numpy as np

from cora.agents.base import Agent, Prediction
from cora.agents.text_features import parse_evidence


class LexiconAgent(Agent):
    def __init__(self, cfg) -> None:  # noqa: ANN001
        super().__init__()
        self.name = cfg.name

    def predict_one(self, prompt: str) -> Prediction:
        ev = parse_evidence(prompt)
        desk = float(np.mean(ev["desk_scores"])) if ev["desk_scores"] else 0.0
        z = 0.6 * desk + 0.4 * ev["sentiment_mean"]
        p = float(1 / (1 + np.exp(-z)))
        return Prediction(p, [p], [], True, "")

    def predict_many(self, prompts: list[str]) -> list[Prediction]:
        for _ in prompts:
            self.usage.add(False)
        return [self.predict_one(p) for p in prompts]
