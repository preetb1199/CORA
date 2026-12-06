"""News acquisition: generic CSV / FNSPID loader, synthetic headlines, and anonymisation."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from cora.data.universe import COMPANY_ALIASES
from cora.utils import rng_for

_COLUMN_CANDIDATES = {
    "date": ["date", "datetime", "published", "time", "timestamp"],
    "ticker": ["ticker", "stock_symbol", "symbol"],
    "headline": ["headline", "article_title", "title"],
}

# Legacy ticker symbol aliases (e.g., Facebook rebranded FB -> META on 2022-06-09; FNSPID indexes FB).
TICKER_ALIASES: dict[str, str] = {"FB": "META"}

_PROSPECTIVE_RE = re.compile(
    r"\b(?:scheduled|preview|ahead of|to defend|ex-?dividend|expected on|set for|"
    r"will be trading|option alert|to report|earnings preview|outlook for)\b",
    re.I,
)
_RETRO_DATE_RE = re.compile(
    r"(?:(?:After Hours|Pre-Market)\s+Most Active|Company News|Stock Market News|"
    r"[A-Za-z]+(?:\s+[A-Za-z]+)?\s+Sector Update|Long Straddle Screener Results|"
    r"Naked Put Trade Ideas|Best Stocks to Buy Now)\s*(?:for|,)\s*"
    r"(?P<d>(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.?\s+\d{1,2}(?:st|nd|rd|th)?(?:,\s*\d{4})?"
    r"|\d{1,2}/\d{1,2}/\d{2,4})\b",
    re.I,
)
_WEEKDAY_WRAP_RE = re.compile(
    r"\bNot(?:able|eworthy)\s+(Monday|Tuesday|Wednesday|Thursday|Friday)\s+Option Activity:", re.I
)
_WEEKDAYS = {"monday": 0, "tuesday": 1, "wednesday": 2, "thursday": 3, "friday": 4}


def is_retrospective_future_dated(pub_date: pd.Timestamp, headline: str) -> bool:
    """Return True if a retrospective market-wrap headline references a market date strictly after pub_date.

    Preserves prospective forward-looking announcements (scheduled earnings, ex-dividend notices, option alerts)
    while filtering upstream timestamp-shifted daily wraps (such as FNSPID's Dec 11-16, 2023 tail anomaly).
    """
    text = str(headline)
    if _PROSPECTIVE_RE.search(text):
        return False
    m = _RETRO_DATE_RE.search(text)
    if m:
        raw = re.sub(r"(\d)(st|nd|rd|th)\b", r"\1", m.group("d").replace(".", ""), flags=re.I)
        has_year = bool(re.search(r"\d{4}$|/\d{2,4}$", raw))
        if not has_year:
            raw = f"{raw}, {pub_date.year}"
        ref = pd.to_datetime(raw, errors="coerce")
        if pd.notna(ref):
            pub_ts = pd.Timestamp(pub_date).normalize()
            ref_ts = ref.normalize()
            # Handle Dec -> Jan year rollover when the headline omits an explicit year
            if not has_year and pub_ts.month == 12 and ref_ts.month == 1:
                ref_ts = ref_ts.replace(year=pub_ts.year + 1)
            delta = (ref_ts - pub_ts).days
            if 1 <= delta <= 14:
                return True
    w = _WEEKDAY_WRAP_RE.search(text)
    if w:
        diff = (_WEEKDAYS[w.group(1).lower()] - pd.Timestamp(pub_date).dayofweek) % 7
        if 1 <= diff <= 4:
            return True
    return False


def filter_retrospective_future_dates(news: pd.DataFrame) -> pd.DataFrame:
    """Drop rows whose headline is a retrospective market wrap stamped earlier than the event date."""
    if news.empty:
        return news.copy()
    dates = pd.to_datetime(news["date"])
    mask = [not is_retrospective_future_dated(d, h) for d, h in zip(dates, news["headline"])]
    return news.loc[mask].reset_index(drop=True)


def _resolve_columns(cols: list[str]) -> dict[str, str]:
    lower = {c.lower(): c for c in cols}
    out = {}
    for target, cands in _COLUMN_CANDIDATES.items():
        hit = next((lower[c] for c in cands if c in lower), None)
        if hit is None:
            raise ValueError(f"Could not find a '{target}' column among {cols}")
        out[hit] = target
    return out


def load_news_csv(path: str | Path, tickers: list[str], start: str, end: str,
                  chunksize: int = 500_000, drop_future_dated: bool = True,
                  normalize_ticker_aliases: bool = False) -> pd.DataFrame:
    """Load a (date, ticker, headline) CSV. Works on multi-GB files (e.g. FNSPID) by chunking."""
    keep = {t.upper() for t in tickers}
    frames = []
    reader = pd.read_csv(path, chunksize=chunksize, low_memory=False)
    mapping: dict[str, str] | None = None
    for chunk in reader:
        if mapping is None:
            mapping = _resolve_columns(list(chunk.columns))
        chunk = chunk[list(mapping)].rename(columns=mapping)
        sym = chunk["ticker"].astype(str).str.upper()
        if normalize_ticker_aliases:
            sym = sym.replace(TICKER_ALIASES)
        chunk = chunk[sym.isin(keep)].copy()
        if chunk.empty:
            continue
        chunk["ticker"] = sym.loc[chunk.index]
        chunk["date"] = pd.to_datetime(chunk["date"], errors="coerce", utc=True).dt.tz_localize(None).dt.normalize()
        frames.append(chunk.dropna(subset=["date", "headline"]))
    if not frames:
        raise ValueError(f"No rows for the configured tickers in {path}")
    news = pd.concat(frames, ignore_index=True)
    news = news[(news["date"] >= pd.Timestamp(start)) & (news["date"] <= pd.Timestamp(end))]
    news["headline"] = news["headline"].astype(str).str.strip()
    news = news.drop_duplicates(["date", "ticker", "headline"]).sort_values("date").reset_index(drop=True)
    if drop_future_dated:
        news = filter_retrospective_future_dates(news)
    return news


_SYN_POS = ["{c} beats quarterly profit expectations", "Analysts upgrade {c} after strong orders",
            "{c} raises full-year outlook", "{c} shares rise on higher demand"]
_SYN_NEG = ["{c} misses quarterly profit expectations", "Analysts downgrade {c} after weak orders",
            "{c} cuts full-year outlook", "{c} shares fall on lower demand"]
_SYN_NEU = ["{c} schedules annual investor day", "{c} names new board member"]


def synthetic_news(panel: pd.DataFrame, seed: int, signal: float = 0.25, rate: float = 0.6) -> pd.DataFrame:
    """Headlines whose polarity is *weakly* informative about the next-5-day outcome (smoke tests only)."""
    rows = []
    names = {t: COMPANY_ALIASES.get(t, [t])[0] for t in panel["asset"].unique()}
    for r in panel.itertuples(index=False):
        rng = rng_for(seed, "news", r.date, r.asset)
        if rng.random() > rate:
            continue
        p_pos = 1 / (1 + np.exp(-signal * 4 * r.u))
        pool = _SYN_POS if rng.random() < p_pos else _SYN_NEG
        if rng.random() < 0.25:
            pool = _SYN_NEU
        # Published on the decision date's *previous* business day so as-of logic can use it.
        pub = pd.Timestamp(r.date) - pd.tseries.offsets.BDay(1)
        rows.append({"date": pub, "ticker": r.asset, "headline": rng.choice(pool).format(c=names[r.asset])})
    return pd.DataFrame(rows, columns=["date", "ticker", "headline"])


def _alias_pattern(alias: str) -> str:
    return r"(?<![A-Za-z])" + re.escape(alias) + r"(?:'s)?(?![A-Za-z])"


_ALIAS_RES = [(t, re.compile(_alias_pattern(a), re.IGNORECASE))
              for t, al in COMPANY_ALIASES.items() for a in sorted(al, key=len, reverse=True)]
_TICKER_RES = [(t, re.compile(r"(?<![A-Za-z$])\$?" + re.escape(t) + r"(?![A-Za-z])")) for t in COMPANY_ALIASES]


def anonymise(text: str, focal: str) -> str:
    """Replace the focal company with 'the company' and any other universe company with 'a peer company'."""
    for t, rx in _ALIAS_RES + _TICKER_RES:
        text = rx.sub("the company" if t == focal else "a peer company", text)
    return re.sub(r"\s+", " ", text).strip()
