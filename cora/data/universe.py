"""Default 30-stock U.S. large-cap universe and name aliases used for anonymisation."""

from __future__ import annotations

COMPANY_ALIASES: dict[str, list[str]] = {
    "AAPL": ["Apple"], "MSFT": ["Microsoft"], "AMZN": ["Amazon"], "GOOGL": ["Alphabet", "Google"],
    "META": ["Meta Platforms", "Meta", "Facebook"], "NVDA": ["Nvidia", "NVIDIA"],
    "JPM": ["JPMorgan Chase", "JPMorgan", "JP Morgan"], "BAC": ["Bank of America"],
    "WFC": ["Wells Fargo"], "GS": ["Goldman Sachs", "Goldman"], "XOM": ["Exxon Mobil", "ExxonMobil", "Exxon"],
    "CVX": ["Chevron"], "JNJ": ["Johnson & Johnson", "J&J"], "PFE": ["Pfizer"],
    "UNH": ["UnitedHealth"], "MRK": ["Merck"], "PG": ["Procter & Gamble", "P&G"],
    "KO": ["Coca-Cola", "Coke"], "PEP": ["PepsiCo", "Pepsi"], "WMT": ["Walmart"],
    "HD": ["Home Depot"], "MCD": ["McDonald's", "McDonalds"], "DIS": ["Disney"], "NKE": ["Nike"],
    "CAT": ["Caterpillar"], "BA": ["Boeing"], "GE": ["General Electric"], "INTC": ["Intel"],
    "CSCO": ["Cisco"], "ORCL": ["Oracle"],
}
DEFAULT_TICKERS: list[str] = list(COMPANY_ALIASES)

STRESS_WINDOWS: list[tuple[str, str]] = [("2020-02-19", "2020-06-30"), ("2022-01-01", "2022-12-31")]
