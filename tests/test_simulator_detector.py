import numpy as np

from cora.config import LoopConfig
from cora.detector import aci_flags, conformal_quantile
from cora.simulator import max_drawdown, sharpe, simulate, target_weights


def test_weights():
    w = target_weights(np.random.default_rng(0).random(30), np.zeros(30, bool), 1.0, 0.1)
    assert abs(w.sum()) < 1e-9 and np.abs(w).sum() <= 1 + 1e-9 and np.abs(w).max() <= 0.1 + 1e-12
    assert not target_weights(np.full(5, 0.9), np.ones(5, bool), 1.0, 0.5).any()


def test_simulate_costs_and_turnover():
    periods = [np.zeros((5, 4)) for _ in range(6)]
    prob = np.tile([0.9, 0.1, 0.6, 0.4], (6, 1))
    r = simulate(prob, np.zeros_like(prob, bool), periods, LoopConfig(turnover_cap=0.3, cost_bps=10, max_weight=1.0))
    assert r.turnover <= 0.3 + 1e-12 and r.daily.sum() < 0 and len(r.period) == 6


def test_simulate_profits_from_signal():
    rng = np.random.default_rng(0)
    periods, probs = [], []
    for _ in range(60):
        mu = rng.normal(0, 0.01, 10)
        periods.append(mu + rng.normal(0, 0.002, (5, 10)))
        probs.append(0.5 + 10 * mu)
    r = simulate(np.clip(np.array(probs), 0, 1), np.zeros((60, 10), bool), periods, LoopConfig(cost_bps=0))
    assert sharpe(r.daily) > 2 and max_drawdown(r.daily) < 0.2


def test_conformal_and_aci_under_shift():
    rng = np.random.default_rng(0)
    t = conformal_quantile(rng.random(999), 0.1)
    assert abs((rng.random(100000) > t).mean() - 0.1) < 0.01
    init = rng.random(300)  # calibration scores ~ U(0,1)
    scores = rng.random((80, 30)) * 0.6 + 0.5  # deployment clean scores shifted upward
    clean = np.ones_like(scores, bool)
    static_fpr = (scores > conformal_quantile(init, 0.1)).mean()
    flags, _ = aci_flags(scores, clean, init, 0.1, 0.05, 300, 10, rng)
    assert static_fpr > 0.2 and abs(flags[40:].mean() - 0.1) < 0.06
