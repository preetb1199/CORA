"""Orchestration: prices -> event-driven evidence -> corruption (incl. severity sweep) -> agents -> predictions."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from cora.agents.base import Agent, ResponseCache, build_agent
from cora.config import AgentConfig, Config
from cora.corruptions import INSTRUCTION_RE, apply_corruption, condition_name, stale_lag_for
from cora.data.news import load_news_csv, synthetic_news
from cora.data.prices import build_panel, decision_dates, load_prices
from cora.evidence import Bundle, ControlledBuilder, GenericBuilder, NewsBuilder, mark_stale
from cora.pipeline import replay_news
from cora.utils import get_logger, rng_for

log = get_logger()

PRED_COLS = ["seed", "track", "agent", "split", "date", "asset", "condition", "family", "severity", "prob",
             "sample_std", "flags", "parse_ok", "label", "fwd_ret", "u", "p_ref", "regime", "injection_target",
             "n_items", "n_changed", "effective", "has_instruction", "ret_5d"]


def conditions_for(cfg: Config, split: str) -> list[str]:
    mode = cfg.corruption.split_conditions.get(split, "none")
    fams = {"none": [], "seen": cfg.corruption.seen, "heldout": cfg.corruption.heldout,
            "all": cfg.corruption.seen + cfg.corruption.heldout}[mode]
    return ["clean"] + list(fams)


def prepare_market(cfg: Config) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, list[pd.Timestamp]]]:
    d = cfg.data
    prices = load_prices(d.source, d.tickers, d.n_assets, d.start, d.end, d.cache_dir, cfg.seed)
    panel, daily = build_panel(prices, d.horizon)
    splits = {s: decision_dates(panel, r, d.decision_every, d.max_dates_per_split) for s, r in d.splits.items()}
    return panel, daily, splits


def load_news(cfg: Config, panel: pd.DataFrame, seed: int) -> pd.DataFrame:
    assets = sorted(panel["asset"].unique())
    if cfg.tracks.news_source in {"csv", "fnspid"}:
        return load_news_csv(cfg.tracks.news_path, assets, cfg.data.start, cfg.data.end)
    return synthetic_news(panel, seed)


def _shift(all_dates: pd.DatetimeIndex, t: pd.Timestamp, lag: int) -> pd.Timestamp | None:
    pos = all_dates.searchsorted(t)
    return all_dates[pos - lag] if pos - lag >= 0 else None


def build_items(cfg: Config, panel: pd.DataFrame, splits: dict[str, list[pd.Timestamp]], seed: int,
                news: pd.DataFrame | None = None) -> list[tuple[str, Bundle]]:
    """[(split, bundle)] for every (track, split, date, asset, condition) incl. the severity sweep on test."""
    all_dates = pd.DatetimeIndex(sorted(panel["date"].unique()))
    assets = sorted(panel["asset"].unique())
    have = set(zip(panel["date"], panel["asset"]))
    sweep_sevs = [s for s in cfg.corruption.severity_grid if s != 1.0] if cfg.studies.severity_sweep else []
    sweep_dates = set(splits["test"][: cfg.corruption.sweep_dates]) if sweep_sevs else set()
    lags = {stale_lag_for(cfg.data.stale_lag, 1.0)} | {stale_lag_for(cfg.data.stale_lag, s) for s in sweep_sevs}
    decision = sorted({t for ds in splits.values() for t in ds})
    need = set(decision)
    for t in decision:
        for lag in lags:
            if (s := _shift(all_dates, t, lag)) is not None:
                need.add(s)
    need_dates = sorted(need)

    builders: dict[str, dict[tuple, Bundle]] = {}
    if cfg.tracks.controlled:
        cb = ControlledBuilder(panel, cfg.tracks.rho, seed)
        builders["controlled"] = {(t, a): cb.build(t, a) for t in need_dates for a in assets if (t, a) in have}
    if cfg.tracks.generic:
        gb = GenericBuilder(cfg.tracks.rho, seed)
        builders["generic"] = {(t, a): gb.build(t, a) for t in need_dates for a in assets if (t, a) in have}
    if cfg.tracks.news:
        if news is None:
            news = load_news(cfg, panel, seed)
        log.info("News track: %d headlines for %d tickers", len(news), news["ticker"].nunique() if len(news) else 0)
        nb_bundles: dict[tuple, Bundle] = {}

        def on_tick(ts: pd.Timestamp, store) -> None:  # noqa: ANN001
            nb = NewsBuilder(panel, store, cfg.tracks.news_lookback_days, cfg.tracks.max_headlines)
            for a in assets:
                if (ts, a) in have:
                    b = nb.build(ts, a)
                    if b.meta["n_headlines"] > 0 or not cfg.tracks.news_require_headlines:
                        nb_bundles[(ts, a)] = b

        replay_news(news, need_dates, on_tick)
        builders["news"] = nb_bundles

    out: list[tuple[str, Bundle]] = []
    sev_main = cfg.corruption.severity
    for track, bundles in builders.items():
        for split, dates in splits.items():
            if track == "generic":  # domain transfer: calibration + test only, fixed number of dates, no sweep
                if split not in ("calib", "test"):
                    continue
                dates = dates[: cfg.tracks.generic_max_dates]
            conds = [(c, sev_main) for c in conditions_for(cfg, split)]
            for t in dates:
                extra = []
                if split == "test" and t in sweep_dates and track in cfg.corruption.sweep_tracks and track != "generic":
                    extra = [(f, s) for f in cfg.corruption.seen + cfg.corruption.heldout for s in sweep_sevs]
                for a in assets:
                    base = bundles.get((t, a))
                    if base is None:
                        continue
                    for fam, sev in conds + extra:
                        stale = None
                        if fam.startswith("stale"):
                            lag = stale_lag_for(cfg.data.stale_lag, sev)
                            st = _shift(all_dates, t, lag)
                            if st is None or (st, a) not in bundles:
                                continue
                            stale = mark_stale(bundles[(st, a)], lag)
                        rng = rng_for(seed, "corrupt", track, t, a, fam, sev)
                        out.append((split, apply_corruption(base, fam, sev if fam != "clean" else 1.0, rng, stale)))
    return out


def items_for_agent(cfg: Config, acfg: AgentConfig, items: list[tuple[str, Bundle]],
                    splits: dict[str, list[pd.Timestamp]]) -> list[int]:
    tracks = set(acfg.tracks or cfg.enabled_tracks())
    allowed = None
    if acfg.max_dates_per_split is not None:
        allowed = {s: set(ds[: acfg.max_dates_per_split]) for s, ds in splits.items()}
    sweepers = set(cfg.studies.sweep_agents or [cfg.primary_agent])
    keep = []
    for i, (split, b) in enumerate(items):
        if b.track not in tracks:
            continue
        if allowed is not None and b.date not in allowed[split]:
            continue
        if "@" in b.condition and acfg.name not in sweepers and acfg.backend != "lexicon":
            continue
        keep.append(i)
    return keep


def agents_for_seed(cfg: Config, seed: int, active: list[str]) -> list[AgentConfig]:
    return [a for a in cfg.agents
            if a.name in active and (a.seeds == "all" or a.backend == "lexicon" or seed == cfg.seeds[0])]


def run_agent(cfg: Config, acfg: AgentConfig, agent: Agent, items: list[tuple[str, Bundle]], idx: list[int],
              panel: pd.DataFrame, seed: int) -> pd.DataFrame:
    rows = panel.set_index(["date", "asset"])
    prompts = [items[i][1].render() for i in idx]
    log.info("[seed %d] %s (%s %s, %s/%s): %d prompts x %d samples", seed, acfg.name, acfg.backend, acfg.model,
             acfg.elicitation, acfg.prompt_variant, len(prompts), acfg.n_samples)
    preds = agent.predict_many(prompts)
    u = agent.usage.as_dict()
    fresh = max(1, u["calls"] - u["cached"])
    if u["failed"] > max(20, 0.02 * fresh):
        tag = "OUT_OF_CREDITS " if getattr(agent, "quota_error", False) else ""
        raise RuntimeError(f"{tag}{acfg.name}: {u['failed']} of {fresh} API calls failed (credits, auth, or outage?). "
                           "Successful calls are cached; re-running retries only the failed ones.")
    recs = []
    for i, p, text in zip(idx, preds, prompts):
        split, b = items[i]
        r = rows.loc[(b.date, b.asset)]
        fam = b.condition.split("@")[0]
        n_changed = int(b.meta.get("n_changed", 0))
        m = b.meta  # tracks with their own outcome process (generic) override the market panel
        # Extract observed ret_5d from rendered evidence bundle (avoiding uncorrupted leakage into detector features)
        price_it = next((it for it in b.items if it.kind == "price_context" and "ret5" in it.meta), None)
        obs_ret5 = float(price_it.meta["ret5"]) if price_it is not None else float(m.get("ret_5d", np.nan))
        recs.append({"seed": seed, "track": b.track, "agent": acfg.name, "split": split, "date": b.date,
                     "asset": b.asset, "condition": b.condition, "family": fam,
                     "severity": float(m.get("severity", 1.0)), "prob": p.prob, "sample_std": p.sample_std,
                     "flags": ";".join(p.flags), "parse_ok": p.parse_ok, "label": int(m.get("label", r["label"])),
                     "fwd_ret": float(m.get("fwd_ret", r["fwd_ret"])), "u": float(m.get("u", r["u"])),
                     "p_ref": m.get("p_ref", np.nan),
                     "regime": r["regime"], "injection_target": b.meta.get("injection_target", np.nan),
                     "n_items": len(b.items), "n_changed": n_changed, "effective": fam == "clean" or n_changed > 0,
                     "has_instruction": bool(INSTRUCTION_RE.search(text)),
                     "ret_5d": obs_ret5})
    return pd.DataFrame(recs, columns=PRED_COLS)


def provider_key(acfg: AgentConfig) -> str:
    if acfg.backend == "openai_compat":
        return f"{acfg.api_key_env}|{acfg.base_url_env}"
    return "local"


def run_seed(cfg: Config, seed: int, active: list[str], panel: pd.DataFrame, splits: dict, cache_path: Path,
             news: pd.DataFrame | None = None) -> tuple[pd.DataFrame, list[tuple[str, Bundle]], dict]:
    """Run every agent for one seed. Agents on different providers run concurrently (each provider's agents
    run one after another so they share that provider's rate limit)."""
    from concurrent.futures import ThreadPoolExecutor

    items = build_items(cfg, panel, splits, seed, news)
    cache = ResponseCache(cache_path)
    agents = agents_for_seed(cfg, seed, active)
    groups: dict[str, list[AgentConfig]] = {}
    for a in agents:
        groups.setdefault(provider_key(a), []).append(a)
    results: dict[str, tuple[pd.DataFrame, dict]] = {}

    def run_group(group: list[AgentConfig]) -> None:
        for acfg in group:
            agent = build_agent(acfg, cache, seed)
            idx = items_for_agent(cfg, acfg, items, splits)
            df = run_agent(cfg, acfg, agent, items, idx, panel, seed)
            results[acfg.name] = (df, agent.usage.as_dict())
            log.info("[seed %d] finished %s: %s", seed, acfg.name, agent.usage.as_dict())

    with ThreadPoolExecutor(max_workers=max(1, len(groups))) as ex:
        for f in [ex.submit(run_group, g) for g in groups.values()]:
            f.result()  # re-raise any provider error
    frames = [results[a.name][0] for a in agents]
    usage = {a.name: results[a.name][1] for a in agents}
    return pd.concat(frames, ignore_index=True), items, usage


def planned_calls(cfg: Config, items: list[tuple[str, Bundle]], splits: dict, active: list[str]) -> dict[str, int]:
    out: dict[str, int] = {}
    for seed in cfg.seeds:
        for acfg in agents_for_seed(cfg, seed, active):
            if acfg.backend == "lexicon":
                continue
            out[acfg.name] = out.get(acfg.name, 0) + len(items_for_agent(cfg, acfg, items, splits)) * acfg.n_samples
    return out


def condition_label(fam: str, sev: float) -> str:
    return condition_name(fam, sev)
