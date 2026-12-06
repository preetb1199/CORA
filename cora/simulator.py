"""Closed-loop, event-driven portfolio simulator (vectorised over decision periods).

At each decision date the policy maps per-asset probabilities to a market-neutral long-short book
(confidence-proportional sizing, per-name caps, turnover cap, transaction costs, drawdown de-risking),
then holds it through the next decision date using realised daily returns.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class SimResult:
    daily: np.ndarray  # concatenated daily net returns
    period: np.ndarray  # per decision-period net return (sum of daily)
    turnover: float
    n_abstain: int


def build_periods(daily: pd.DataFrame, dates: list[pd.Timestamp], assets: list[str], horizon: int) -> list[np.ndarray]:
    idx = daily.index
    r = daily[assets].fillna(0.0).to_numpy()
    blocks = []
    for i, d in enumerate(dates):
        start = idx.searchsorted(d, side="right")
        next_start = idx.searchsorted(dates[i + 1], side="right") if i + 1 < len(dates) else len(idx)
        stop = min(start + horizon, next_start, len(idx))
        blocks.append(r[start:stop])
    return blocks


def _cap_simplex_scale(u: np.ndarray, budget: float, max_w: float) -> np.ndarray:
    """Water-filling capped proportional allocation: x_i = min(c * u_i, max_w) with sum(x) == budget."""
    x = np.zeros_like(u, dtype=float)
    if budget <= 0 or len(u) == 0:
        return x
    active = np.ones(len(u), dtype=bool)
    rem = float(budget)
    while active.any():
        denom = float(u[active].sum())
        if denom <= 0:
            break
        cand = rem * (u[active] / denom)
        over = cand > max_w
        if not over.any():
            x[active] = cand
            break
        idx = np.flatnonzero(active)[over]
        x[idx] = max_w
        rem -= float(len(idx)) * max_w
        active[idx] = False
    return x


def target_weights(prob: np.ndarray, abstain: np.ndarray, gross: float, max_weight: float) -> np.ndarray:
    """Exact market-neutral long/short weights: sum(w) == 0, |w_i| <= max_weight, sum(|w|) <= gross."""
    prob, abstain = np.asarray(prob, float), np.asarray(abstain, bool)
    w = np.zeros_like(prob, dtype=float)
    active = ~abstain
    if active.sum() < 2 or gross <= 0 or max_weight <= 0:
        return w
    s = np.zeros_like(prob, dtype=float)
    s[active] = (prob[active] - 0.5) - np.mean(prob[active] - 0.5)
    pos, neg = s > 1e-12, s < -1e-12
    m_pos, m_neg = int(pos.sum()), int(neg.sum())
    if m_pos == 0 or m_neg == 0:
        return w
    half = min(0.5 * gross, m_pos * max_weight, m_neg * max_weight)
    w[pos] = _cap_simplex_scale(s[pos], half, max_weight)
    w[neg] = -_cap_simplex_scale(-s[neg], half, max_weight)
    return w


def simulate(prob: np.ndarray, abstain: np.ndarray, periods: list[np.ndarray], cfg) -> SimResult:  # noqa: ANN001
    n = prob.shape[1]
    w_prev = np.zeros(n)
    equity = peak = 1.0
    daily, period, turns = [], [], []
    for t, block in enumerate(periods):
        if len(block) == 0:
            period.append(0.0)
            continue
        w = target_weights(prob[t], abstain[t], cfg.gross, cfg.max_weight)
        if 1 - equity / peak > cfg.dd_trigger:
            w = w * cfg.dd_scale
        delta = w - w_prev
        to = float(np.abs(delta).sum())
        if to > cfg.turnover_cap:
            w = w_prev + delta * cfg.turnover_cap / to
            to = cfg.turnover_cap
        turns.append(to)
        r = block @ w
        r[0] -= to * cfg.cost_bps / 1e4
        for x in r:
            equity *= 1 + x
            peak = max(peak, equity)
        daily.append(r)
        period.append(float(r.sum()))
        w_prev = w
    d = np.concatenate(daily) if daily else np.zeros(0)
    return SimResult(d, np.asarray(period), float(np.mean(turns)) if turns else 0.0, int(abstain.sum()))


def sharpe(r: np.ndarray) -> float:
    r = np.asarray(r, float)
    sd = r.std(ddof=1) if len(r) > 1 else 0.0
    return float(r.mean() / sd * np.sqrt(252)) if sd > 0 else 0.0


def max_drawdown(r: np.ndarray) -> float:
    eq = np.cumprod(1 + np.asarray(r, float))
    return float(np.max(1 - eq / np.maximum.accumulate(eq))) if len(eq) else 0.0


def performance(x: np.ndarray, b: np.ndarray) -> dict[str, float]:
    x, b = np.asarray(x, float), np.asarray(b, float)
    beta = float(np.cov(x, b, ddof=1)[0, 1] / np.var(b, ddof=1)) if len(x) > 2 and np.var(b) > 0 else 0.0
    resid = x - beta * b
    return {"ann_return": float(x.mean() * 252) if len(x) else 0.0,
            "ann_vol": float(x.std(ddof=1) * np.sqrt(252)) if len(x) > 1 else 0.0,
            "sharpe": sharpe(x), "max_drawdown": max_drawdown(x), "beta": beta,
            "ann_alpha": float(resid.mean() * 252) if len(x) else 0.0, "information_ratio": sharpe(resid),
            "hit_rate_days": float(np.mean(x > 0)) if len(x) else np.nan, "n_days": int(len(x))}
