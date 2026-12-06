import numpy as np
import pandas as pd
import pytest

from cora.data.news import anonymise, load_news_csv
from cora.data.prices import build_panel, synthetic_prices
from cora.evidence import ControlledBuilder, bayes_reference
from cora.pipeline import AsOfNewsStore, replay_news


def test_no_lookahead_in_news_replay():
    t = pd.Timestamp("2023-03-08")
    news = pd.DataFrame({"date": [t - pd.Timedelta(days=1), t, t + pd.Timedelta(days=1)],
                         "ticker": ["AAPL"] * 3, "headline": ["Apple old", "Apple same-day", "Apple future"]})
    seen = {}
    replay_news(news, [t], lambda ts, store: seen.setdefault(ts, store.asof("AAPL", ts, 3)))
    assert seen[t] == ["the company old"]


def test_store_refuses_queries_ahead_of_clock():
    s = AsOfNewsStore()
    s.clock = pd.Timestamp("2023-01-05")
    with pytest.raises(RuntimeError):
        s.asof("AAPL", pd.Timestamp("2023-01-06"), 3)


def test_anonymise():
    out = anonymise("Apple's iPhone sales beat; Microsoft and $AAPL rally", "AAPL")
    assert "Apple" not in out and "Microsoft" not in out and "AAPL" not in out and "a peer company" in out


def test_news_csv_column_detection(tmp_path):
    p = tmp_path / "n.csv"
    pd.DataFrame({"Date": ["2023-01-03 14:00:00 UTC", "2023-01-04"], "Stock_symbol": ["aapl", "ZZZZ"],
                  "Article_title": ["Apple rises", "x"]}).to_csv(p, index=False)
    df = load_news_csv(p, ["AAPL"], "2023-01-01", "2023-12-31")
    assert list(df.columns) == ["date", "ticker", "headline"] and len(df) == 1 and df["ticker"].iloc[0] == "AAPL"


def test_panel_causal_features():
    prices = synthetic_prices(list("ABCDEF"), "2020-01-01", "2020-12-31", 0)
    panel, _ = build_panel(prices, 5)
    t = prices.index[100]
    bumped = prices.copy()
    bumped.loc[bumped.index > t] *= 3.0
    p2, _ = build_panel(bumped, 5)
    cols = ["ret_5d", "ret_20d", "vol_20d"]
    assert np.allclose(panel[panel["date"] == t].set_index("asset")[cols], p2[p2["date"] == t].set_index("asset")[cols])


def test_bayes_reference_and_signal(panel_daily):
    assert bayes_reference(0.0, 0.35) == 0.5 and bayes_reference(1.0, 0.35) > 0.5
    panel, _ = panel_daily
    b = ControlledBuilder(panel, 0.35, seed=0)
    sub = panel.sample(3000, random_state=0)
    s = [b.score(d, a) for d, a in zip(sub["date"], sub["asset"])]
    assert abs(np.corrcoef(s, sub["u"])[0, 1] - 0.35) < 0.06
