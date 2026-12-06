"""Calibration metrics, exact Murphy decomposition, Cox logistic / Liang-Zeger Wald tests, and recalibrators."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import chi2
from scipy.stats import f as f_dist
from sklearn.isotonic import IsotonicRegression

EPS = 1e-6


def clip_prob(p: np.ndarray) -> np.ndarray:
    return np.clip(np.asarray(p, float), EPS, 1 - EPS)


def logit(p: np.ndarray) -> np.ndarray:
    q = clip_prob(p)
    return np.log(q / (1 - q))


def brier(p: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean((np.asarray(p, float) - np.asarray(y, float)) ** 2))


def log_loss(p: np.ndarray, y: np.ndarray) -> float:
    q, y = clip_prob(p), np.asarray(y, float)
    return float(-np.mean(y * np.log(q) + (1 - y) * np.log(1 - q)))


def _bins(p: np.ndarray, n_bins: int) -> np.ndarray:
    """Cumulative-midpoint equal-mass binning safe for binary, discrete, constant, and point-mass inputs."""
    p = np.asarray(p, float)
    if n_bins < 1:
        raise ValueError("n_bins must be >= 1")
    n = len(p)
    if n == 0:
        return np.empty(0, dtype=int)
    uniq, inv, counts = np.unique(p, return_inverse=True, return_counts=True)
    if len(uniq) <= n_bins:
        return inv.astype(int)
    cum_before = np.cumsum(counts) - counts
    mid = cum_before + 0.5 * counts
    raw_bin = np.minimum(n_bins - 1, np.floor(n_bins * mid / n).astype(int))
    _, b_uniq = np.unique(raw_bin, return_inverse=True)
    return b_uniq[inv].astype(int)


def _bin_stats(p: np.ndarray, y: np.ndarray, n_bins: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    p, y = np.asarray(p, float), np.asarray(y, float)
    if len(p) == 0:
        return np.empty(0), np.empty(0), np.empty(0, dtype=int)
    b = _bins(p, n_bins)
    n = np.bincount(b)
    return np.bincount(b, p) / n, np.bincount(b, y) / n, n


def ece(p: np.ndarray, y: np.ndarray, n_bins: int = 10) -> float:
    """Equal-mass Expected Calibration Error (safe for discrete/binary inputs)."""
    pm, ym, n = _bin_stats(p, y, n_bins)
    if len(n) == 0:
        return float("nan")
    return float(np.sum((n / n.sum()) * np.abs(pm - ym)))


def ece_equal_width(p: np.ndarray, y: np.ndarray, n_bins: int = 10) -> float:
    """Equal-width [0, 1] Expected Calibration Error for binning-sensitivity checks."""
    p, y = np.asarray(p, float), np.asarray(y, float)
    if n_bins < 1:
        raise ValueError("n_bins must be >= 1")
    if len(p) == 0:
        return float("nan")
    idx = np.minimum(n_bins - 1, np.floor(np.clip(p, 0.0, 1.0) * n_bins).astype(int))
    total = 0.0
    n_tot = len(p)
    for k in range(n_bins):
        m = idx == k
        if m.any():
            total += (m.sum() / n_tot) * abs(float(p[m].mean()) - float(y[m].mean()))
    return float(total)


def ece_unique(p: np.ndarray, y: np.ndarray) -> float:
    """Exact unbinned (unique-probability) ECE."""
    p, y = np.asarray(p, float), np.asarray(y, float)
    if len(p) == 0:
        return float("nan")
    _, inv = np.unique(p, return_inverse=True)
    n = np.bincount(inv)
    pm = np.bincount(inv, p) / n
    ym = np.bincount(inv, y) / n
    return float(np.sum((n / n.sum()) * np.abs(pm - ym)))


def reliability_table(p: np.ndarray, y: np.ndarray, n_bins: int = 10) -> pd.DataFrame:
    pm, ym, n = _bin_stats(p, y, n_bins)
    return pd.DataFrame({"p_mean": pm, "y_mean": ym, "n": n})


def murphy(p: np.ndarray, y: np.ndarray, n_bins: int = 10) -> dict[str, float]:
    """Exact finite-bin Murphy (1973) Brier decomposition: Brier = REL - RES + UNC + WBR."""
    p, y = np.asarray(p, float), np.asarray(y, float)
    if len(p) == 0:
        return {"reliability": float("nan"), "resolution": float("nan"),
                "uncertainty": float("nan"), "residual": float("nan")}
    b = _bins(p, n_bins)
    n = np.bincount(b)
    pm = np.bincount(b, p) / n
    ym = np.bincount(b, y) / n
    w = n / n.sum()
    ybar = float(np.mean(y))
    rel = float(np.sum(w * (pm - ym) ** 2))
    res = float(np.sum(w * (ym - ybar) ** 2))
    unc = float(np.mean((y - ybar) ** 2))
    dp, dy = p - pm[b], y - ym[b]
    wbr = float(np.mean(dp**2 - 2.0 * dp * dy))
    return {"reliability": rel, "resolution": res, "uncertainty": unc, "residual": wbr}


def overconfidence(p: np.ndarray, y: np.ndarray) -> float:
    """Mean (stated confidence - correctness); positive means overconfident."""
    p, y = np.asarray(p, float), np.asarray(y, int)
    return float(np.mean(np.maximum(p, 1 - p) - ((p >= 0.5).astype(int) == y)))


def fit_logistic(x: np.ndarray, y: np.ndarray, ridge: float = 1e-6) -> tuple[np.ndarray, float]:
    """Minimise negative log-likelihood (+ tiny ridge for separation). Returns (beta, log_lik)."""
    x, y = np.asarray(x, float), np.asarray(y, float)

    def nll_grad(b: np.ndarray) -> tuple[float, np.ndarray]:
        z = np.clip(x @ b, -30, 30)
        p = 1 / (1 + np.exp(-z))
        loss = float(np.sum(np.logaddexp(0, z) - y * z) + 0.5 * ridge * np.sum(b**2))
        grad = x.T @ (p - y) + ridge * b
        return loss, grad

    res = minimize(nll_grad, np.zeros(x.shape[1]), jac=True, method="BFGS")
    z = np.clip(x @ res.x, -30, 30)
    ll = float(np.sum(y * z - np.logaddexp(0, z)))
    return res.x, ll


def fit_logistic_mle(x: np.ndarray, y: np.ndarray, max_iters: int = 50) -> tuple[np.ndarray, float, str]:
    """Unpenalized damped Newton-Raphson logistic MLE with conditioning & separation checks."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    n, p = x.shape
    if n == 0 or not (np.all(np.isfinite(x)) and np.all(np.isfinite(y))) or len(np.unique(y)) < 2:
        return np.full(p, np.nan), np.nan, "degenerate_data"
    sv = np.linalg.svd(x, compute_uv=False)
    if sv[-1] <= 1e-10 * max(1.0, sv[0]):
        return np.full(p, np.nan), np.nan, "rank_deficient_design"

    def _ll(b: np.ndarray) -> float:
        eta = x @ b
        return float(np.sum(y * eta - np.logaddexp(0.0, eta)))

    beta = np.zeros(p, dtype=float)
    ll = _ll(beta)
    for _ in range(max_iters):
        eta = x @ beta
        if np.max(np.abs(eta)) > 25.0 or np.max(np.abs(beta)) > 25.0:
            return beta, ll, "quasi_separation"
        mu = expit(eta)
        w = mu * (1.0 - mu)
        grad = x.T @ (y - mu)
        if np.max(np.abs(grad)) < 1e-8:
            return beta, ll, "ok"
        hess = (x * w[:, None]).T @ x
        hess = 0.5 * (hess + hess.T)
        eig_h = np.linalg.eigvalsh(hess)
        if eig_h[0] <= 1e-12 * max(1.0, eig_h[-1]):
            return beta, ll, "singular_hessian"
        step = np.linalg.solve(hess, grad)
        alpha_step = 1.0
        accepted = False
        for _ in range(25):
            cand = beta + alpha_step * step
            if np.max(np.abs(x @ cand)) <= 28.0 and np.max(np.abs(cand)) <= 28.0:
                ll_cand = _ll(cand)
                if ll_cand >= ll - 1e-12:
                    beta, ll = cand, ll_cand
                    accepted = True
                    break
            alpha_step *= 0.5
        if not accepted:
            return beta, ll, "quasi_separation"
        if np.max(np.abs(alpha_step * step)) < 1e-9:
            return beta, ll, "ok"
    eta = x @ beta
    grad = x.T @ (y - expit(eta))
    if np.max(np.abs(grad)) < 1e-5 and np.max(np.abs(eta)) <= 25.0:
        return beta, ll, "ok"
    return beta, ll, "non_convergent"


def clustered_logistic_wald(
    x: np.ndarray,
    y: np.ndarray,
    clusters: np.ndarray,
    R: np.ndarray,
    r: np.ndarray,
    g_eff_override: int | None = None,
    min_clusters: int = 5,
) -> dict[str, Any]:
    """Liang-Zeger cluster-robust sandwich covariance Wald test for H0: R @ beta == r."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    clusters = np.asarray(clusters)
    R, r = np.asarray(R, float), np.asarray(r, float)
    q = int(R.shape[0])
    beta, ll, status = fit_logistic_mle(x, y)
    _, inv = np.unique(clusters, return_inverse=True)
    g = int(inv.max()) + 1 if len(inv) else 0
    g_eff = g if g_eff_override is None else int(g_eff_override)
    base: dict[str, Any] = {
        "beta": beta, "ll": ll, "wald": np.nan, "p_value": np.nan,
        "p_chi2": np.nan, "p_f": np.nan, "n_clusters": g, "n_clusters_eff": g_eff, "status": status,
    }
    if status != "ok":
        return base
    if g < min_clusters or g_eff < min_clusters:
        base["status"] = "too_few_clusters"
        return base

    mu = expit(x @ beta)
    w = mu * (1.0 - mu)
    H = (x * w[:, None]).T @ x
    H = 0.5 * (H + H.T)
    eig_h = np.linalg.eigvalsh(H)
    if eig_h[0] <= 1e-12 * max(1.0, eig_h[-1]):
        base["status"] = "singular_hessian"
        return base
    H_inv = np.linalg.inv(H)

    u_obs = x * (y - mu)[:, None]
    U_g = np.zeros((g, x.shape[1]), dtype=float)
    np.add.at(U_g, inv, u_obs)
    M = (g / (g - 1.0)) * (U_g.T @ U_g)
    V_cl = H_inv @ M @ H_inv
    V_cl = 0.5 * (V_cl + V_cl.T)

    delta = R @ beta - r
    Sigma_R = R @ V_cl @ R.T
    Sigma_R = 0.5 * (Sigma_R + Sigma_R.T)
    eig_r = np.linalg.eigvalsh(Sigma_R)
    if np.allclose(delta, 0.0, atol=1e-10) and eig_r[0] <= 1e-14:
        return {**base, "wald": 0.0, "p_value": 1.0, "p_chi2": 1.0, "p_f": 1.0, "status": "identical_groups"}
    if eig_r[0] <= 1e-12 * max(1.0, eig_r[-1]):
        base["status"] = "singular_vcov"
        return base

    wald = max(0.0, float(delta @ np.linalg.solve(Sigma_R, delta)))
    p_chi2 = float(chi2.sf(wald, q))
    p_f = float(f_dist.sf(wald / q, q, max(1, g_eff - 1)))
    return {**base, "wald": wald, "p_value": p_f, "p_chi2": p_chi2, "p_f": p_f, "status": "ok"}


def _ll_fixed(p: np.ndarray, y: np.ndarray) -> float:
    q, y = clip_prob(p), np.asarray(y, float)
    return float(np.sum(y * np.log(q) + (1 - y) * np.log(1 - q)))


def cox_test(p: np.ndarray, y: np.ndarray, clusters: np.ndarray | None = None) -> dict[str, Any]:
    """Cox (1958) calibration test H0: (intercept, slope) = (0, 1). Uses Liang-Zeger Wald when clusters given."""
    p, y = np.asarray(p, float), np.asarray(y, float)
    lp = logit(p)
    x = np.column_stack([np.ones_like(lp), lp])
    if clusters is None:
        beta, ll1, status = fit_logistic_mle(x, y)
        if status != "ok":
            beta, ll1 = fit_logistic(x, y)
            lr = max(0.0, 2.0 * (ll1 - _ll_fixed(p, y)))
            return {"intercept": float(beta[0]), "slope": float(beta[1]), "lr": lr, "wald": np.nan,
                    "p_value": float(chi2.sf(lr, 2)), "p_chi2": float(chi2.sf(lr, 2)), "p_f": np.nan,
                    "n_clusters": None, "status": status}
        lr = max(0.0, 2.0 * (ll1 - _ll_fixed(p, y)))
        pval = float(chi2.sf(lr, 2))
        return {"intercept": float(beta[0]), "slope": float(beta[1]), "lr": lr, "wald": np.nan,
                "p_value": pval, "p_chi2": pval, "p_f": np.nan, "n_clusters": None, "status": status}
    res = clustered_logistic_wald(x, y, clusters, np.eye(2), np.array([0.0, 1.0]))
    lr_naive = max(0.0, 2.0 * (res["ll"] - _ll_fixed(p, y))) if np.isfinite(res["ll"]) else np.nan
    return {
        "intercept": float(res["beta"][0]),
        "slope": float(res["beta"][1]),
        "wald": res["wald"],
        "p_value": res["p_value"],
        "p_chi2": res["p_chi2"],
        "p_f": res["p_f"],
        "n_clusters": res["n_clusters"],
        "lr_naive": lr_naive,
        "p_naive": float(chi2.sf(lr_naive, 2)) if np.isfinite(lr_naive) else np.nan,
        "status": res["status"],
    }


def calibration_shift_test(
    p: np.ndarray,
    y: np.ndarray,
    group: np.ndarray,
    clusters: np.ndarray | None = None,
) -> dict[str, Any]:
    """Test H0: identical logistic calibration across group in {0, 1} (c = d = 0). Cluster-robust when clusters given."""
    lp, g, y = logit(p), np.asarray(group, float), np.asarray(y, float)
    one = np.ones_like(lp)
    x1 = np.column_stack([one, lp, g, g * lp])
    R = np.array([[0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]])
    r = np.zeros(2)
    if clusters is None:
        _, ll0, st0 = fit_logistic_mle(np.column_stack([one, lp]), y)
        _, ll1, st1 = fit_logistic_mle(x1, y)
        if st0 != "ok" or st1 != "ok":
            _, ll0 = fit_logistic(np.column_stack([one, lp]), y)
            _, ll1 = fit_logistic(x1, y)
        lr = max(0.0, 2.0 * (ll1 - ll0))
        pval = float(chi2.sf(lr, 2))
        return {"lr": lr, "wald": np.nan, "p_value": pval, "p_chi2": pval, "p_f": np.nan,
                "n_clusters": None, "status": st1}
    cl = np.asarray(clusters)
    c0 = set(cl[g == 0])
    c1 = set(cl[g == 1])
    g0, g1 = len(c0), len(c1)
    g_eff = min(g0, g1) if c0.isdisjoint(c1) else len(c0 | c1)
    res = clustered_logistic_wald(x1, y, cl, R, r, g_eff_override=g_eff)
    if g0 < 5 or g1 < 5:
        res.update({"wald": np.nan, "p_value": np.nan, "p_chi2": np.nan, "p_f": np.nan,
                    "status": "too_few_clusters_in_group"})
    _, ll0, st0 = fit_logistic_mle(np.column_stack([one, lp]), y)
    lr_naive = (max(0.0, 2.0 * (res["ll"] - ll0))
                if st0 == "ok" and res["status"] == "ok" and np.isfinite(res["ll"]) else np.nan)
    return {
        "shift_intercept": float(res["beta"][2]),
        "shift_slope": float(res["beta"][3]),
        "wald": res["wald"],
        "p_value": res["p_value"],
        "p_chi2": res["p_chi2"],
        "p_f": res["p_f"],
        "n_clusters": res["n_clusters"],
        "n_clusters_eff": res["n_clusters_eff"],
        "lr_naive": lr_naive,
        "p_naive": float(chi2.sf(lr_naive, 2)) if np.isfinite(lr_naive) else np.nan,
        "status": res["status"],
    }


class PlattRecalibrator:
    def __init__(self) -> None:
        self.beta = np.array([0.0, 1.0])

    def fit(self, p: np.ndarray, y: np.ndarray) -> PlattRecalibrator:
        lp = logit(p)
        self.beta, _ = fit_logistic(np.column_stack([np.ones_like(lp), lp]), y)
        return self

    def predict(self, p: np.ndarray) -> np.ndarray:
        z = np.clip(self.beta[0] + self.beta[1] * logit(p), -30, 30)
        return 1 / (1 + np.exp(-z))


class IsotonicRecalibrator:
    def __init__(self) -> None:
        self.iso = IsotonicRegression(y_min=EPS, y_max=1 - EPS, out_of_bounds="clip")

    def fit(self, p: np.ndarray, y: np.ndarray) -> IsotonicRecalibrator:
        self.iso.fit(np.asarray(p, float), np.asarray(y, float))
        return self

    def predict(self, p: np.ndarray) -> np.ndarray:
        return np.asarray(self.iso.predict(np.asarray(p, float)), float)
