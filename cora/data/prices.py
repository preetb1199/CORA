"""Price acquisition (yfinance or synthetic) and the (date, asset) outcome panel."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

from cora.data.universe import DEFAULT_TICKERS, STRESS_WINDOWS
from cora.utils import get_logger, stable_hash

log = get_logger()


def stress_mask(dates: pd.DatetimeIndex) -> np.ndarray:
    mask = np.zeros(len(dates), dtype=bool)
    for a, b in STRESS_WINDOWS:
        mask |= (dates >= pd.Timestamp(a)) & (dates <= pd.Timestamp(b))
    return mask


def synthetic_prices(tickers: list[str], start: str, end: str, seed: int) -> pd.DataFrame:
    """One-factor market model with volatility spikes in the stress windows (offline smoke tests)."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, end)
    stress = stress_mask(dates)
    n = len(tickers)
    mkt = rng.normal(0.0003, np.where(stress, 0.028, 0.011))
    beta = rng.uniform(0.7, 1.3, n)
    idio = rng.uniform(0.010, 0.020, n)[None, :] * np.where(stress, 1.8, 1.0)[:, None]
    rets = mkt[:, None] * beta[None, :] + rng.normal(0.0, 1.0, (len(dates), n)) * idio
    prices = 100.0 * np.exp(np.cumsum(np.log1p(rets), axis=0))
    return pd.DataFrame(prices, index=dates, columns=tickers)


def yfinance_prices(tickers: list[str], start: str, end: str, cache_dir: str | Path) -> pd.DataFrame:
    cache = Path(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / f"prices_{stable_hash(sorted(tickers), start, end)[:12]}.csv"
    if path.exists():
        return pd.read_csv(path, index_col=0, parse_dates=True)
    import time

    import yfinance as yf  # optional dependency

    log.info("Downloading %d tickers from Yahoo Finance (%s..%s)", len(tickers), start, end)
    raw = None
    for attempt in range(6):  # Yahoo rate-limits aggressively; back off and retry
        try:
            raw = yf.download(tickers, start=start, end=end, auto_adjust=True, progress=False, threads=False)
            if raw is not None and len(raw) > 100:
                break
        except Exception as e:  # noqa: BLE001
            log.warning("Yahoo download failed (%s); retrying", e)
        time.sleep(60 * (attempt + 1))
    if raw is None or len(raw) <= 100:
        raise RuntimeError("Yahoo Finance download failed repeatedly (rate limit?); the supervisor will retry later")
    close = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw[["Close"]]
    close = close.reindex(columns=tickers).dropna(how="all").ffill()
    missing = [t for t in tickers if close[t].isna().mean() > 0.05]
    if missing:
        raise RuntimeError(f"Too much missing price data for {missing}")
    close = close.dropna()
    close.to_csv(path)
    return close


def load_prices(source: str, tickers: list[str] | None, n_assets: int, start: str, end: str,
                cache_dir: str, seed: int) -> pd.DataFrame:
    tickers = (tickers or DEFAULT_TICKERS)[:n_assets]
    if source == "synthetic":
        return synthetic_prices(tickers, start, end, seed)
    if source == "yfinance":
        return yfinance_prices(tickers, start, end, cache_dir)
    raise ValueError(f"Unknown price source '{source}'")


def build_panel(prices: pd.DataFrame, horizon: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (panel, daily_returns).

    panel columns: date, asset, fwd_ret, label, u (cross-sectional normal score of fwd_ret),
    ret_5d, ret_20d, vol_20d, regime. Features use prices <= t only; outcomes use (t, t+h].
    """
    daily = prices.pct_change()
    fwd = prices.shift(-horizon) / prices - 1.0
    feats = {
        "fwd_ret": fwd,
        "ret_5d": prices / prices.shift(5) - 1.0,
        "ret_20d": prices / prices.shift(20) - 1.0,
        "vol_20d": daily.rolling(20).std() * np.sqrt(252),
    }
    panel = pd.concat({k: v.stack() for k, v in feats.items()}, axis=1).dropna()
    panel.index.names = ["date", "asset"]
    panel = panel.reset_index()
    med = panel.groupby("date")["fwd_ret"].transform("median")
    panel = panel[panel["fwd_ret"] != med].copy()
    panel["label"] = (panel["fwd_ret"] > med.loc[panel.index]).astype(int)
    ranks = panel.groupby("date")["fwd_ret"].rank(method="average")
    counts = panel.groupby("date")["fwd_ret"].transform("count")
    panel["u"] = norm.ppf((ranks - 0.5) / counts)
    panel["regime"] = np.where(stress_mask(pd.DatetimeIndex(panel["date"])), "stress", "normal")
    return panel.reset_index(drop=True), daily


def decision_dates(panel: pd.DataFrame, ranges: list[list[str]], every: int,
                   max_dates: int | None = None) -> list[pd.Timestamp]:
    all_dates = pd.DatetimeIndex(sorted(panel["date"].unique()))
    chosen: list[pd.Timestamp] = []
    for a, b in ranges:
        in_range = all_dates[(all_dates >= pd.Timestamp(a)) & (all_dates <= pd.Timestamp(b))]
        chosen.extend(list(in_range[::every]))
    chosen = sorted(set(chosen))
    if max_dates is not None:
        chosen = chosen[:max_dates]
    return chosen
