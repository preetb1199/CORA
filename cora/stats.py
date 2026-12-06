"""Statistical inference: cluster bootstrap, moving-block bootstrap, exact permutation, Holm, Wilson, McNemar."""

from __future__ import annotations

import itertools
from collections.abc import Callable

import numpy as np
import pandas as pd
from scipy.stats import binomtest, norm, rankdata, spearmanr


def fast_auroc(score: np.ndarray, label: np.ndarray) -> float:
    """Tie-aware AUROC via Mann-Whitney U (identical to sklearn.metrics.roc_auc_score, ~10x faster)."""
    s = np.asarray(score, float)
    y = np.asarray(label, int)
    n1 = int(y.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    r = rankdata(s)
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


class _View:
    """Tiny dict-like view over pre-extracted numpy arrays (avoids pandas indexing inside bootstrap loops)."""

    def __init__(self, arrays: dict[str, np.ndarray]):
        self._a = arrays

    def __getitem__(self, k: str) -> np.ndarray:
        return self._a[k]

    def __len__(self) -> int:
        return len(next(iter(self._a.values())))


def cluster_bootstrap_multi(
    df: pd.DataFrame,
    cluster_col: str,
    fn: Callable[[_View], list[float]],
    n_boot: int,
    seed: int,
    alpha: float = 0.05,
    min_clusters: int = 5,
) -> list[tuple[float, float, float]]:
    """Date-clustered bootstrap returning [(est, lo, hi), ...] for every statistic in fn()."""
    if len(df) == 0:
        return [(np.nan, np.nan, np.nan)]
    cols = {c: df[c].to_numpy() for c in df.columns if c != cluster_col}
    est = fn(_View(cols))
    keys, inv = np.unique(df[cluster_col].to_numpy(), return_inverse=True)
    if len(keys) < min_clusters:
        return [(float(e), np.nan, np.nan) for e in est]
    order = np.argsort(inv, kind="mergesort")
    splits = np.flatnonzero(np.diff(inv[order])) + 1
    groups = np.split(order, splits)
    n = len(groups)
    rng = np.random.default_rng(seed)
    draws = np.empty((n_boot, len(est)))
    for b in range(n_boot):
        idx = np.concatenate([groups[i] for i in rng.integers(0, n, n)])
        draws[b] = fn(_View({c: a[idx] for c, a in cols.items()}))
    out = []
    for j, e in enumerate(est):
        col = draws[:, j]
        col = col[np.isfinite(col)]
        if len(col) < 10:
            out.append((float(e), np.nan, np.nan))
        else:
            lo, hi = np.percentile(col, [100 * alpha / 2, 100 * (1 - alpha / 2)])
            out.append((float(e), float(lo), float(hi)))
    return out


def cluster_bootstrap(
    df: pd.DataFrame,
    cluster_col: str,
    fn: Callable[[_View], float],
    n_boot: int,
    seed: int,
    alpha: float = 0.05,
    min_clusters: int = 5,
) -> tuple[float, float, float]:
    return cluster_bootstrap_multi(df, cluster_col, lambda v: [fn(v)], n_boot, seed, alpha, min_clusters)[0]


def moving_block_bootstrap_dist(
    x: np.ndarray,
    fn: Callable[[np.ndarray], float],
    block_len: int,
    n_boot: int,
    seed: int,
    alpha: float = 0.05,
) -> tuple[float, float, float, np.ndarray]:
    """Kunsch (1989) moving-block bootstrap returning (est, lo, hi, boot_samples)."""
    if block_len < 1:
        raise ValueError(f"block_len must be >= 1, got {block_len}")
    x = np.asarray(x)
    t = len(x)
    if t == 0:
        return np.nan, np.nan, np.nan, np.array([], dtype=float)
    est = float(fn(x))
    if t < 2 * block_len:
        return est, np.nan, np.nan, np.array([], dtype=float)
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(t / block_len))
    vals = []
    for _ in range(n_boot):
        starts = rng.integers(0, t - block_len + 1, n_blocks)
        rows = np.concatenate([np.arange(s, s + block_len) for s in starts])[:t]
        v = fn(x[rows])
        if np.isfinite(v):
            vals.append(float(v))
    arr = np.asarray(vals, dtype=float)
    if len(arr) < 10:
        return est, np.nan, np.nan, arr
    lo, hi = np.percentile(arr, [100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)])
    return est, float(lo), float(hi), arr


def moving_block_bootstrap(
    x: np.ndarray,
    fn: Callable[[np.ndarray], float],
    block_len: int,
    n_boot: int,
    seed: int,
    alpha: float = 0.05,
) -> tuple[float, float, float]:
    """Kunsch (1989) moving-block bootstrap for a time-indexed array x of shape (T, ...)."""
    est, lo, hi, _ = moving_block_bootstrap_dist(x, fn, block_len, n_boot, seed, alpha)
    return est, lo, hi


def spearman_perm_test(
    x: np.ndarray,
    y: np.ndarray,
    max_exact: int = 8,
    n_perm: int = 10_000,
    seed: int = 0,
) -> tuple[float, float]:
    """Spearman rank correlation with exact/MC two-sided permutation p-value for small n."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    n = len(x)
    if n < 3:
        return np.nan, np.nan
    rx, ry = rankdata(x), rankdata(y)
    sx, sy = rx - rx.mean(), ry - ry.mean()
    denom = float(np.sqrt(np.dot(sx, sx) * np.dot(sy, sy)))
    if denom <= 1e-15:
        return np.nan, np.nan
    rho = float(np.clip(np.dot(sx, sy) / denom, -1.0, 1.0))
    obs_abs = abs(float(np.dot(sx, sy)))
    tol = 1e-12 * denom

    if n <= max_exact:
        sx_list = sx.tolist()
        count = 0
        total = 0
        for perm in itertools.permutations(sy.tolist()):
            total += 1
            dot = sum(a * b for a, b in zip(sx_list, perm))
            if abs(dot) >= obs_abs - tol:
                count += 1
        return rho, float(count / total)

    if n <= 15:
        rng = np.random.default_rng(seed)
        idx = np.argsort(rng.random((n_perm, n)), axis=1)
        dots = sy[idx] @ sx
        count = int(np.sum(np.abs(dots) >= obs_abs - tol))
        return rho, float((count + 1) / (n_perm + 1))

    res = spearmanr(x, y)
    return float(res.statistic), float(res.pvalue)


def holm(pvals: list[float]) -> list[float]:
    """Holm-Bonferroni step-down adjusted p-values (preserving NaN entries)."""
    p = np.asarray(pvals, dtype=float)
    adj = np.full(len(p), np.nan, dtype=float)
    valid = np.flatnonzero(np.isfinite(p))
    m = len(valid)
    if m == 0:
        return adj.tolist()
    pv = np.clip(p[valid], 0.0, 1.0)
    order = np.argsort(pv, kind="mergesort")
    running = 0.0
    for rank, pos in enumerate(order):
        running = max(running, (m - rank) * pv[pos])
        adj[valid[pos]] = min(1.0, running)
    return adj.tolist()


def wilson(k: int, n: int, alpha: float = 0.05) -> tuple[float, float, float]:
    """Wilson score confidence interval clamped strictly to [0.0, 1.0]."""
    if n <= 0:
        return np.nan, np.nan, np.nan
    if k < 0 or k > n:
        raise ValueError(f"wilson requires 0 <= k <= n, got k={k}, n={n}")
    z = float(norm.ppf(1.0 - alpha / 2.0))
    phat = float(k / n)
    denom = 1.0 + z**2 / n
    centre = (phat + z**2 / (2.0 * n)) / denom
    half = z * np.sqrt(phat * (1.0 - phat) / n + z**2 / (4.0 * n**2)) / denom
    lo = 0.0 if k == 0 else max(0.0, float(centre - half))
    hi = 1.0 if k == n else min(1.0, float(centre + half))
    return phat, lo, hi


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar test on discordant pair counts (b, c)."""
    return 1.0 if b + c == 0 else float(binomtest(min(b, c), b + c, 0.5).pvalue)
