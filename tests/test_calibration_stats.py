import numpy as np
import pandas as pd

from cora import calibration as cal
from cora.stats import cluster_bootstrap, holm, mcnemar_exact, moving_block_bootstrap, wilson


def _data(n=20000, seed=0, temp=1.0):
    rng = np.random.default_rng(seed)
    z = rng.normal(0, 1.2, n)
    y = (rng.random(n) < 1 / (1 + np.exp(-z))).astype(int)
    return 1 / (1 + np.exp(-z * temp)), y


def test_calibrated_vs_overconfident():
    p, y = _data()
    assert cal.ece(p, y) < 0.02 and abs(cal.cox_test(p, y)["slope"] - 1) < 0.08
    q, yq = _data(temp=2.5)
    c = cal.cox_test(q, yq)
    assert c["slope"] < 0.6 and c["p_value"] < 1e-6 and cal.overconfidence(q, yq) > 0.03


def test_murphy_and_shift_and_recal():
    p, y = _data(n=5000)
    m = cal.murphy(p, y, 20)
    assert abs((m["reliability"] - m["resolution"] + m["uncertainty"]) - cal.brier(p, y)) < 0.01
    p1, y1 = _data(seed=1)
    p2, y2 = _data(seed=2, temp=2.5)
    g = np.r_[np.zeros(len(p1)), np.ones(len(p2))]
    assert cal.calibration_shift_test(np.r_[p1, p2], np.r_[y1, y2], g)["p_value"] < 1e-6
    q, yq = _data(temp=2.5, seed=5)
    for r in (cal.PlattRecalibrator(), cal.IsotonicRecalibrator()):
        assert cal.ece(r.fit(p2, y2).predict(q), yq) < cal.ece(q, yq) / 2


def test_fit_logistic_matches_known():
    rng = np.random.default_rng(0)
    x = rng.normal(size=50000)
    y = (rng.random(50000) < 1 / (1 + np.exp(-(0.5 + 2 * x)))).astype(int)
    beta, _ = cal.fit_logistic(np.column_stack([np.ones_like(x), x]), y)
    assert np.allclose(beta, [0.5, 2.0], atol=0.06)


def test_stats():
    assert np.allclose(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
    p, lo, hi = wilson(0, 34)
    assert p == 0 and 0.09 < hi < 0.11
    assert mcnemar_exact(0, 0) == 1.0 and mcnemar_exact(0, 10) < 0.01
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"c": np.repeat(np.arange(100), 10), "x": rng.normal(1, 1, 1000)})
    est, lo, hi = cluster_bootstrap(df, "c", lambda d: d["x"].mean(), 300, 0)
    assert lo < 1 < hi
    x = rng.normal(0.001, 0.01, (500, 1))
    est, lo, hi = moving_block_bootstrap(x, lambda a: a[:, 0].mean(), 10, 200, 0)
    assert lo < est < hi


def test_fast_auroc_matches_sklearn():
    from sklearn.metrics import roc_auc_score

    from cora.stats import fast_auroc

    rng = np.random.default_rng(3)
    s = np.round(rng.random(2000), 2)  # ties
    y = (rng.random(2000) < s).astype(int)
    assert abs(fast_auroc(s, y) - roc_auc_score(y, s)) < 1e-12
    assert np.isnan(fast_auroc(s, np.zeros(2000)))
