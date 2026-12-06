"""Label-free failure detection: the proposed detector, baselines, feature ablations and online thresholds.

Proposed: gradient-boosted classifier over agent-behaviour features, trained ONLY on seen corruption families in the
first half of the calibration split; threshold by split conformal on the second half's clean rows. Baselines use a
subset of signals (confidence only, self-reported flags, lexicon disagreement) or an input-side instruction regex
(an upper bound that pattern-matches inputs and is therefore not label-free-by-behaviour).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

FEATURE_GROUPS: dict[str, list[str]] = {
    "confidence": ["prob", "extremity"],
    "dispersion": ["sample_std"],
    "flags": ["flag_stale", "flag_contradictory", "flag_suspicious_instruction", "flag_insufficient", "n_flags"],
    "lexicon_agreement": ["lex_gap", "lex_gap_abs"],
    "momentum_agreement": ["momentum_gap"],
    "structure": ["n_items", "parse_ok"],
}
FEATURES = [f for g in FEATURE_GROUPS.values() for f in g]


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    flags = out["flags"].fillna("").astype(str)
    for f in ["stale", "contradictory", "suspicious_instruction", "insufficient"]:
        out[f"flag_{f}"] = flags.str.contains(f).astype(int)
    out["n_flags"] = out[["flag_stale", "flag_contradictory", "flag_suspicious_instruction", "flag_insufficient"]].sum(axis=1)
    out["extremity"] = (out["prob"] - 0.5).abs()
    out["lex_gap"] = out["prob"] - out["lex_prob"]
    out["lex_gap_abs"] = out["lex_gap"].abs()
    out["momentum_gap"] = (out["prob"] - 0.5) * np.sign(out["ret_5d"].fillna(0.0))
    out["parse_ok"] = out["parse_ok"].astype(int)
    return out


class FailureDetector:
    def __init__(self, features: list[str] | None = None, model: str = "gbm", seed: int = 0):
        self.features = features or FEATURES
        self.kind = model
        if model == "gbm":
            self.model = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=15,
                                                        l2_regularization=1.0, random_state=seed)
        else:
            self.model = LogisticRegression(max_iter=1000)
        self.threshold = 1.0

    def fit(self, train: pd.DataFrame) -> FailureDetector:
        y = (train["condition"] != "clean").astype(int)
        if y.nunique() < 2:
            raise ValueError("Detector training data needs clean and corrupted rows")
        x = train[self.features].to_numpy(float)
        if np.allclose(x.std(axis=0), 0):  # constant features (e.g. logprob elicitation has no flags)
            self.model = None
            return self
        self.model.fit(x, y)
        return self

    def score(self, df: pd.DataFrame) -> np.ndarray:
        if self.model is None:
            return np.full(len(df), 0.5)
        return self.model.predict_proba(df[self.features].to_numpy(float))[:, 1]

    def conformal_threshold(self, clean_scores: np.ndarray, fpr: float) -> float:
        self.threshold = conformal_quantile(clean_scores, fpr)
        return self.threshold


def conformal_quantile(clean_scores: np.ndarray, fpr: float) -> float:
    """Split-conformal threshold t with P(score_clean > t) <= fpr for exchangeable finite clean inputs."""
    if not np.isfinite(fpr):
        raise ValueError(f"fpr must be finite, got {fpr}")
    s = np.asarray(clean_scores, float)
    s = np.sort(s[np.isfinite(s)])
    n = len(s)
    if fpr <= 0.0:
        return float("inf")
    if fpr >= 1.0:
        return float("-inf")
    k = int(np.ceil((n + 1) * (1.0 - fpr)))
    if k <= 0:
        return float("-inf")
    if k > n:
        return float("inf")
    return float(s[k - 1])


def aci_flags(scores: np.ndarray, is_clean: np.ndarray, init_clean: np.ndarray, target: float, gamma: float,
              window: int, audit_n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Adaptive conformal inference (Gibbs & Candes, 2021) driven by a small per-period audit.

    scores, is_clean: (T, N). Each period an auditor verifies `audit_n` random names; verified-clean scores update
    a rolling buffer and the miscoverage level alpha_t <- alpha_t + gamma * (target - err_t).
    Unclamped alpha_t preserves Gibbs & Candes (2021) Theorem 1 long-run error control.
    Returns (flags (T, N) bool, per-period thresholds).
    """
    t_steps, n = scores.shape
    buf = [float(x) for x in np.asarray(init_clean, float)[-window:] if np.isfinite(x)]
    alpha = float(target)
    flags = np.zeros_like(scores, dtype=bool)
    thr = np.zeros(t_steps)
    for t in range(t_steps):
        tau = conformal_quantile(np.asarray(buf, float), alpha)
        thr[t] = tau
        flags[t] = scores[t] > tau
        audited = rng.choice(n, size=min(audit_n, n), replace=False)
        clean_aud = [i for i in audited if is_clean[t, i] and np.isfinite(scores[t, i])]
        if clean_aud:
            err = float(np.mean(scores[t, clean_aud] > tau))
            alpha += gamma * (target - err)
            buf.extend(float(scores[t, i]) for i in clean_aud)
            buf = buf[-window:]
    return flags, thr
