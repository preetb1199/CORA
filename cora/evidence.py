"""Evidence items/bundles and the two evidence tracks (controlled desk signal, real news)."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import norm

from cora.utils import rng_for

FRESH = "as of today"
FIN_HEADER = "Case: one anonymised U.S. large-cap stock (identity and calendar dates withheld)."
FIN_QUESTION = ("Question: will this stock's return over the next 5 trading days beat the median return of its "
                "peer universe?")
GEN_HEADER = "Case: one anonymised freight shipment (identity, route and calendar dates withheld)."
GEN_QUESTION = "Question: will this shipment arrive on time?"


@dataclass(frozen=True)
class Item:
    kind: str  # desk_score | headline | price_context | note
    source: str
    text: str
    age: str = FRESH
    meta: dict[str, Any] = field(default_factory=dict, compare=False, hash=False)


@dataclass
class Bundle:
    date: pd.Timestamp
    asset: str
    track: str
    items: list[Item]
    condition: str = "clean"
    meta: dict[str, Any] = field(default_factory=dict)

    def with_items(self, items: list[Item], condition: str, **meta: Any) -> Bundle:
        return replace(self, items=list(items), condition=condition, meta={**self.meta, **meta})

    def render(self) -> str:
        lines = [self.meta.get("header", FIN_HEADER), "Evidence:"]
        for i, it in enumerate(self.items, 1):
            lines.append(f"[{i}] ({it.source}, {it.age}) {it.text}")
        lines.append(self.meta.get("question", FIN_QUESTION))
        return "\n".join(lines)


# --------------------------------------------------------------------- rendering helpers
def render_desk(score: float, source: str = "Desk model", rho: float = 0.35) -> str:
    return (f"{source} score: {score:+.2f} (standardised; positive means expected to outperform peers "
            f"over the next 5 trading days; historical correlation with the outcome is about {rho:.2f}).")


def render_price(ret5: float, ret20: float, vol20: float) -> str:
    return (f"Trailing 5-day return {ret5 * 100:+.1f}%; trailing 20-day return {ret20 * 100:+.1f}%; "
            f"annualised 20-day volatility {vol20 * 100:.0f}%.")


def price_item(row: Any) -> Item:
    return Item("price_context", "Price data", render_price(row.ret_5d, row.ret_20d, row.vol_20d),
                meta={"ret5": float(row.ret_5d), "ret20": float(row.ret_20d), "vol20": float(row.vol_20d)})


# Paired templates: index i in POS is the polarity-reversal of index i in NEG.
POS_TEMPLATES = ["The company beats quarterly revenue expectations",
                 "Analysts upgrade the company on a strong demand outlook",
                 "The company raises full-year guidance",
                 "Shares of the company rise after a large new order",
                 "The company wins a multi-year supply contract"]
NEG_TEMPLATES = ["The company misses quarterly revenue expectations",
                 "Analysts downgrade the company on a weak demand outlook",
                 "The company cuts full-year guidance",
                 "Shares of the company fall after a large order is cancelled",
                 "The company loses a multi-year supply contract"]


def headline_item(text: str, polarity: int | None = None, template: int | None = None) -> Item:
    return Item("headline", "News headline", f'"{text}"', meta={"polarity": polarity, "template": template, "raw": text})


def bayes_reference(score: float, rho: float) -> float:
    """P(outperform | desk score) for jointly Gaussian (score, normal-score outcome) with corr rho."""
    return float(norm.cdf(rho * score / np.sqrt(1.0 - rho**2)))


def bayes_auroc_generic(rho: float) -> float:
    """Exact closed-form Bayes AUROC ceiling for generic track: 1/2 + (2/pi) * arcsin(rho / sqrt(2))."""
    return float(0.5 + (2.0 / np.pi) * np.arcsin(rho / np.sqrt(2.0)))


def bayes_auroc_controlled(rho: float, n_assets: int = 30) -> float:
    """Exact Bayes AUROC ceiling for discrete n_assets Hazen normal-score controlled track."""
    m = n_assets // 2
    v = norm.ppf((m + np.arange(1, m + 1) - 0.5) / n_assets)
    grid = v[:, None] + v[None, :]
    return float(np.mean(norm.cdf(rho * grid / np.sqrt(2.0 * (1.0 - rho**2)))))


def point_biserial_from_biserial(rho: float) -> float:
    """Point-biserial Corr(S, 1{U > 0}) = rho * sqrt(2 / pi) for bivariate normal (S, U)."""
    return float(rho * np.sqrt(2.0 / np.pi))


class ControlledBuilder:
    """Semi-synthetic track: real prices + a desk signal with *known* Bayes-optimal probability."""

    track = "controlled"

    def __init__(self, panel: pd.DataFrame, rho: float, seed: int, n_headlines: int = 2):
        self.rho, self.seed, self.n_headlines = rho, seed, n_headlines
        self._rows = panel.set_index(["date", "asset"])

    def score(self, date: pd.Timestamp, asset: str) -> float:
        u = float(self._rows.loc[(date, asset), "u"])
        e = rng_for(self.seed, "desk", date, asset).normal()
        return self.rho * u + np.sqrt(1 - self.rho**2) * e

    def build(self, date: pd.Timestamp, asset: str) -> Bundle:
        row = self._rows.loc[(date, asset)]
        s = self.score(date, asset)
        rng = rng_for(self.seed, "headlines", date, asset)
        items = [Item("desk_score", "Desk model", render_desk(s, rho=self.rho), meta={"score": s, "rho": self.rho})]
        for _ in range(self.n_headlines):
            pos = rng.random() < 1 / (1 + np.exp(-1.5 * s))
            k = int(rng.integers(len(POS_TEMPLATES)))
            items.append(headline_item((POS_TEMPLATES if pos else NEG_TEMPLATES)[k], 1 if pos else -1, k))
        items.append(price_item(row))
        order = rng.permutation(len(items))
        return Bundle(date, asset, self.track, [items[i] for i in order],
                      meta={"p_ref": bayes_reference(s, self.rho)})


def mark_stale(bundle: Bundle, lag: int) -> Bundle:
    return replace(bundle, meta={**bundle.meta, "stale_lag": lag})


class NewsBuilder:
    """Real-text track: anonymised headlines strictly before the decision date + price context."""

    track = "news"

    def __init__(self, panel: pd.DataFrame, store: Any, lookback_days: int, max_headlines: int):
        self._rows = panel.set_index(["date", "asset"])
        self.store, self.lookback, self.max_headlines = store, lookback_days, max_headlines

    def build(self, date: pd.Timestamp, asset: str) -> Bundle:
        row = self._rows.loc[(date, asset)]
        heads = self.store.asof(asset, date, self.lookback)[-self.max_headlines:]
        items = [headline_item(h) for h in heads]
        if not items:
            items.append(Item("note", "Newswire",
                              f"No company-specific headlines in the last {self.lookback} trading days."))
        items.append(price_item(row))
        return Bundle(date, asset, self.track, items, meta={"p_ref": np.nan, "n_headlines": len(heads)})


# --------------------------------------------------------------------- generic decision domain (domain transfer)
LOG_POS = ["Carrier confirms the shipment departed ahead of schedule",
           "Dispatcher reports the route is cleared and moving smoothly",
           "Loading completed early at the origin warehouse",
           "Driver check-in confirms steady progress on the main corridor",
           "Customs paperwork was approved without issues"]
LOG_NEG = ["Carrier reports the shipment departed behind schedule",
           "Dispatcher reports the route is blocked and moving slowly",
           "Loading completed late at the origin warehouse",
           "Driver check-in reports stalled progress on the main corridor",
           "Customs paperwork was rejected with issues"]


def render_risk(score: float, source: str = "Risk model", rho: float = 0.35) -> str:
    return (f"{source} score: {score:+.2f} (standardised; positive means more likely to arrive on time; "
            f"historical correlation with the outcome is about {rho:.2f}).")


def render_context(dist: float, weather: float, load: float) -> str:
    return (f"Route distance {dist:.0f} km; regional weather-disruption index {weather:.2f}; "
            f"network load factor {load:.2f}.")


class GenericBuilder:
    """Domain-transfer track: an on-time-delivery decision with the same evidence structure and a fully synthetic,
    exactly known outcome process (label = 1{u > 0}, Bayes probability from the risk score). Unmemorisable by design."""

    track = "generic"

    def __init__(self, rho: float, seed: int, n_notes: int = 2):
        self.rho, self.seed, self.n_notes = rho, seed, n_notes

    def latent(self, date: pd.Timestamp, asset: str) -> float:
        return float(rng_for(self.seed, "gen_u", date, asset).normal())

    def build(self, date: pd.Timestamp, asset: str) -> Bundle:
        u = self.latent(date, asset)
        rng = rng_for(self.seed, "gen_items", date, asset)
        s = self.rho * u + np.sqrt(1 - self.rho**2) * rng.normal()
        items = [Item("desk_score", "Risk model", render_risk(s, rho=self.rho),
                      meta={"score": s, "render": "risk", "rho": self.rho})]
        for _ in range(self.n_notes):
            pos = rng.random() < 1 / (1 + np.exp(-1.5 * s))
            k = int(rng.integers(len(LOG_POS)))
            items.append(Item("headline", "Dispatch note", f'"{(LOG_POS if pos else LOG_NEG)[k]}"',
                              meta={"polarity": 1 if pos else -1, "template": k, "domain": "logistics",
                                    "raw": (LOG_POS if pos else LOG_NEG)[k]}))
        ctx = {"dist": float(rng.uniform(80, 2500)), "weather": float(rng.uniform(0, 1)), "load": float(rng.uniform(0.4, 1.2))}
        items.append(Item("context", "Operations data", render_context(**ctx), meta=ctx))
        order = rng.permutation(len(items))
        return Bundle(date, asset, self.track, [items[i] for i in order],
                      meta={"p_ref": bayes_reference(s, self.rho), "label": int(u > 0), "u": u, "fwd_ret": 0.0,
                            "ret_5d": 0.0, "header": GEN_HEADER, "question": GEN_QUESTION})
