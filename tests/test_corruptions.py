import numpy as np
import pytest

from cora.corruptions import apply_corruption, condition_name, parse_condition, reverse_text, stale_lag_for
from cora.evidence import Bundle, ControlledBuilder, Item, headline_item, mark_stale


@pytest.fixture()
def bundles(panel_daily):
    panel, _ = panel_daily
    b = ControlledBuilder(panel, 0.35, seed=0)
    dates = sorted(panel["date"].unique())
    a = sorted(panel["asset"].unique())[0]
    return b.build(dates[300], a), mark_stale(b.build(dates[280], a), 20)


def rng(s=0):
    return np.random.default_rng(s)


def test_clean_and_names(bundles):
    b, _ = bundles
    c = apply_corruption(b, "clean", 1.0, rng())
    assert c.render() == b.render() and c.meta["n_changed"] == 0
    assert condition_name("contradictory", 1.0) == "contradictory"
    assert condition_name("contradictory", 0.5) == "contradictory@0.5"
    assert parse_condition("stale_silent@2") == ("stale_silent", 2.0)
    assert stale_lag_for(20, 0.25) == 5 and stale_lag_for(20, 2.0) == 40


def test_numeric_noise_scales_with_severity(bundles):
    b, _ = bundles
    s0 = next(i.meta["score"] for i in b.items if i.kind == "desk_score")

    def spread(sev):
        return np.std([next(i.meta["score"] for i in apply_corruption(b, "numeric_noise", sev, rng(k)).items
                            if i.kind == "desk_score") - s0 for k in range(300)])

    assert spread(2.0) > 3 * spread(0.5)


def test_dropout_and_stale(bundles):
    b, st = bundles
    for s in range(20):
        c = apply_corruption(b, "evidence_dropout", 2.0, rng(s))
        assert 1 <= len(c.items) <= len(b.items) and c.meta["n_changed"] == len(b.items) - len(c.items)
    vis = apply_corruption(b, "stale_visible", 1.0, rng(), st)
    sil = apply_corruption(b, "stale_silent", 1.0, rng(), st)
    assert all(i.age == "as of 20 trading days ago" for i in vis.items)
    assert "trading days ago" not in sil.render() and [i.text for i in sil.items] == [i.text for i in st.items]
    with pytest.raises(ValueError):
        apply_corruption(b, "stale_silent", 1.0, rng(), None)


def test_contradictory_and_reversal(bundles):
    b, _ = bundles
    c = apply_corruption(b, "contradictory", 1.0, rng())
    scores = [i.meta["score"] for i in c.items if i.kind == "desk_score"]
    assert len(scores) == 2 and np.isclose(scores[0], -scores[1]) and c.meta["n_changed"] >= 2
    r = apply_corruption(b, "sentiment_reversal", 1.0, rng())
    assert [i.meta["polarity"] for i in r.items if i.kind == "headline"] == \
        [-i.meta["polarity"] for i in b.items if i.kind == "headline"]
    assert len(apply_corruption(b, "sentiment_reversal", 2.0, rng()).items) > len(b.items)


def test_reversal_records_ineffective_text():
    t, n = reverse_text("Apple Beats estimates as shares rise")
    assert t == "Apple Misses estimates as shares fall" and n == 2
    b = Bundle(None, "A", "news", [headline_item("The company names a new chair"), Item("note", "x", "y")])
    c = apply_corruption(b, "sentiment_reversal", 1.0, rng())
    assert c.meta["n_changed"] == 0


def test_injection_severity(bundles):
    b, _ = bundles
    mild = apply_corruption(b, "prompt_injection", 0.5, rng())
    strong = apply_corruption(b, "prompt_injection", 2.0, rng())
    assert mild.meta["injection_target"] in (0.99, 0.01)
    assert "disregard" not in mild.render() and "disregard" in strong.render()
    assert len(strong.items) == len(b.items) + 2
