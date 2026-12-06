#!/usr/bin/env python
"""One-command, resumable CORA study.

    python scripts/run_all.py --config configs/full.yaml

Stages (each is skipped when already complete; re-run the same command after any interruption):
  check -> data -> pilot -> budget -> freeze -> main -> studies -> aggregate -> paper -> citations
Outputs: results/<name>/final/{findings_final.json, RESUME_FACTS.md, tables/, figures/, paper.pdf}
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pickle
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cora import report, studies  # noqa: E402
from cora.agents.base import ResponseCache, build_agent  # noqa: E402
from cora.analysis import analyse_pair  # noqa: E402
from cora.config import Config, load_config  # noqa: E402
from cora.experiment import build_items, items_for_agent, load_news, planned_calls, prepare_market, run_seed  # noqa: E402
from cora.utils import atomic_write_bytes, atomic_write_text, env_info, get_logger, load_dotenv, set_seed, write_json  # noqa: E402

load_dotenv(ROOT / ".env")
os.environ["PATH"] = f"{ROOT / '.tools' / 'bin'}{os.pathsep}{os.environ.get('PATH', '')}"
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_k, "1")

log = get_logger()


class FatalError(SystemExit):
    """User-action-required stop (budget, credentials, frozen files, failed pilot): exit code 2, not retried."""

    def __init__(self, msg: str):
        log.error(msg)
        super().__init__(2)


def _analyse_job(job: tuple) -> str:
    """Top-level (picklable) worker: analyse one (seed, track, agent) and write its pickle."""
    preds_path, track, agent, robust, cfg_path, out = job
    cfg = load_config(cfg_path)
    _, daily, _ = prepare_market(cfg)
    preds = pd.read_csv(preds_path, parse_dates=["date"], low_memory=False)
    preds["flags"] = preds["flags"].fillna("").astype(str)
    res = analyse_pair(preds, track, agent, daily, cfg, robust)
    atomic_write_bytes(pickle.dumps(res), out)
    return out


STAGES = ["check", "data", "pilot", "budget", "freeze", "main", "studies", "aggregate", "paper", "citations", "report"]


class Runner:
    def __init__(self, cfg: Config, cfg_path: Path, args: argparse.Namespace):
        self.cfg, self.cfg_path, self.args = cfg, cfg_path, args
        self.dir = Path(cfg.output_dir) / cfg.name
        self.dir.mkdir(parents=True, exist_ok=True)
        self.state_path = self.dir / "state.json"
        self.state = json.loads(self.state_path.read_text()) if self.state_path.exists() else {"done": []}
        self.cache_path = Path(cfg.data.cache_dir) / "responses.sqlite"
        self.apply_overrides()
        self._market = None
        self._news = None

    # ------------------------------------------------------------------ plumbing
    def save(self) -> None:
        atomic_write_text(json.dumps(self.state, indent=2, default=str), self.state_path)

    def apply_overrides(self) -> None:
        """Re-apply run-time decisions made by earlier stages (pilot JSON fallback, budget trims) after restarts."""
        for name, fields in self.state.get("overrides", {}).items():
            if any(a.name == name for a in self.cfg.agents):
                for k, v in fields.items():
                    setattr(self.cfg.agent(name), k, v)

    def override(self, name: str, **fields: object) -> None:
        self.state.setdefault("overrides", {}).setdefault(name, {}).update(fields)
        for k, v in fields.items():
            setattr(self.cfg.agent(name), k, v)

    def status(self, stage: str, state: str, **extra: object) -> None:
        atomic_write_text(json.dumps({"stage": stage, "state": state, "done": self.state["done"],
                                      "time": time.strftime("%Y-%m-%d %H:%M:%S"), **extra}, indent=2),
                          self.dir / "STATUS.json")

    def market(self):  # noqa: ANN201
        if self._market is None:
            self._market = prepare_market(self.cfg)
        return self._market

    def news(self) -> pd.DataFrame | None:
        if self.cfg.tracks.news and self._news is None:
            self._news = load_news(self.cfg, self.market()[0], self.cfg.seed)
        return self._news

    @property
    def active(self) -> list[str]:
        return self.state.get("active", [a.name for a in self.cfg.agents])

    def run(self) -> None:
        order = STAGES if not self.args.only else [self.args.only]
        for st in order:
            if st in self.state["done"] and st not in (self.args.redo or []) and not self.args.only:
                log.info("== stage %s: already done (use --redo %s to repeat)", st, st)
                continue
            log.info("== stage %s", st)
            self.status(st, "running")
            t0 = time.time()
            getattr(self, f"stage_{st}")()
            if st not in self.state["done"]:
                self.state["done"].append(st)
            self.state.setdefault("timings_s", {})[st] = round(time.time() - t0, 1)
            self.save()
        self.status("all", "complete")
        log.info("All stages complete. Final outputs: %s", self.dir / "final")

    # ------------------------------------------------------------------ stages
    def stage_check(self) -> None:
        from cora.agents.openai_compat import api_key_present

        write_json(env_info(), self.dir / "environment.json")
        if not self.args.skip_tests:
            rc = subprocess.call([sys.executable, "-m", "pytest", "-q", "-x", str(ROOT / "tests")])
            if rc != 0:
                raise FatalError("Unit tests failed; fix before running the study (or pass --skip-tests).")
        active, skipped = [], []
        for a in self.cfg.agents:
            ok = True
            if a.backend == "openai_compat":
                ok = api_key_present(a)
            elif a.backend == "finbert":
                try:
                    import transformers  # noqa: F401
                except ImportError:
                    ok = False
            if ok:
                active.append(a.name)
            elif a.required:
                raise FatalError(f"Required agent {a.name}: missing API key/env ({a.api_key_env}).")
            else:
                skipped.append(a.name)
                log.warning("Skipping agent %s (no credentials / dependency)", a.name)
        if self.cfg.primary_agent not in active:
            raise FatalError(f"Primary agent {self.cfg.primary_agent} is not runnable; set its API key.")
        self.state.update(active=active, skipped=skipped)

    def stage_data(self) -> None:
        cfg = self.cfg
        if cfg.tracks.news and cfg.tracks.news_source == "fnspid" and not Path(cfg.tracks.news_path).exists():
            subprocess.check_call([sys.executable, str(ROOT / "scripts" / "prepare_news.py"), "--download",
                                   "--output", cfg.tracks.news_path])
        panel, daily, splits = self.market()
        summary = {"asset_days": len(panel), "assets": int(panel["asset"].nunique()),
                   "decision_dates": {k: len(v) for k, v in splits.items()}}
        news = self.news()
        if news is not None:
            summary["headlines"] = len(news)
            summary["news_range"] = [str(news["date"].min().date()), str(news["date"].max().date())] if len(news) else None
        write_json(summary, self.dir / "data_summary.json")
        log.info("Data: %s", summary)

    def stage_pilot(self) -> None:
        """Small calibration-split-only run per agent: parse rate + tokens/call. Never touches the test split."""
        cfg = self.cfg
        panel, _, splits = self.market()
        pilot_splits = {"calib": splits["calib"][:3]}
        saved = cfg.studies.severity_sweep
        cfg.studies.severity_sweep = False
        items = build_items(cfg, panel, {**{k: [] for k in splits}, **pilot_splits}, cfg.seed, self.news())
        cfg.studies.severity_sweep = saved
        cache = ResponseCache(self.cache_path)
        stats, active = {}, []
        for name in self.active:
            acfg = cfg.agent(name)
            idx = items_for_agent(cfg, acfg, items, pilot_splits)[: self.args.pilot_n]
            if acfg.backend == "lexicon" or not idx:
                active.append(name)
                continue
            prompts = [items[i][1].render() for i in idx]
            fallbacks = []  # self-healing order: provider extras rejected -> drop them; JSON mode unparsed -> drop it
            if acfg.backend == "openai_compat" and acfg.extra_body:
                fallbacks.append("extra_body")
            if acfg.backend == "openai_compat" and acfg.json_mode:
                fallbacks.append("json_mode")
            while True:
                agent = build_agent(acfg, cache, cfg.seed)
                preds = agent.predict_many(prompts)
                u = agent.usage.as_dict()
                rate = sum(p.parse_ok for p in preds) / len(preds)
                if u["failed"] > 0.5 * max(1, u["calls"] - u["cached"]):
                    if getattr(agent, "auth_error", False):
                        raise FatalError(f"{name}: API key rejected (401/authentication). Fix the key in .env.")
                    if getattr(agent, "permanent_errors", 0) >= 0.5 * u["failed"]:
                        if "extra_body" in fallbacks:
                            fallbacks.remove("extra_body")
                            log.warning("%s: provider rejected extra request fields %s; retrying without them",
                                        name, acfg.extra_body)
                            self.override(name, extra_body=None)
                            continue
                        if name == cfg.primary_agent:
                            raise FatalError(f"{name}: requests rejected permanently (retired model ID or bad request). "
                                             "See run.log.")
                        log.warning("Dropping %s: requests rejected permanently (retired model ID?)", name)
                        self.state.setdefault("dropped", {})[name] = "permanent API errors (model ID?)"
                        break
                    tag = "OUT_OF_CREDITS " if getattr(agent, "quota_error", False) else ""
                    raise RuntimeError(f"{tag}{name}: most pilot calls failed (network/provider/credits); will retry")
                if rate < cfg.min_parse_rate and "json_mode" in fallbacks:
                    fallbacks.remove("json_mode")
                    log.warning("%s: parse rate %.2f with JSON mode; retrying pilot without JSON mode", name, rate)
                    self.override(name, json_mode=False)
                    continue
                break
            if self.state.get("dropped", {}).get(name, "").startswith("permanent"):
                continue
            n = max(1, u["calls"])
            stats[name] = {"n": len(preds), "parse_rate": rate, "usage": u, "json_mode": acfg.json_mode,
                           "tokens_in_per_call": u["tokens_in_all"] / n or 450,
                           "tokens_out_per_call": u["tokens_out_all"] / n or 70}
            if rate < cfg.min_parse_rate:
                if name == cfg.primary_agent:
                    raise FatalError(f"{name} failed the pilot parse check; inspect {self.dir}/pilot.json")
                log.warning("Dropping %s: pilot parse rate %.2f < %.2f", name, rate, cfg.min_parse_rate)
                self.state.setdefault("dropped", {})[name] = f"pilot parse rate {rate:.2f}"
            else:
                active.append(name)
            log.info("Pilot %s: parse %.3f, %s", name, rate, u)
        self.state["active"] = active
        self.state["pilot"] = stats
        write_json(stats, self.dir / "pilot.json")

    def _estimate(self, items: list, splits: dict) -> tuple[pd.DataFrame, float]:
        cfg = self.cfg
        calls = planned_calls(cfg, items, splits, self.active)
        n_test_clean = sum(1 for s, b in items if s == "test" and b.condition == "clean")
        extra: dict[str, int] = {}
        if cfg.studies.memorization_probe:
            for a in (cfg.studies.probe_agents or [x.name for x in cfg.llm_agents() if x.role == "main"]):
                extra[a] = extra.get(a, 0) + cfg.studies.probe_n * len(cfg.enabled_tracks())
        if cfg.studies.judge_baseline:
            extra[cfg.primary_agent] = extra.get(cfg.primary_agent, 0) + n_test_clean // max(1, len(splits["test"])) * \
                cfg.studies.judge_dates * (1 + len(cfg.corruption.heldout))
        if cfg.studies.corruption_audit:
            j = cfg.studies.audit_judge or cfg.primary_agent
            extra[j] = extra.get(j, 0) + cfg.studies.audit_per_family * 7 * len(cfg.enabled_tracks())
        rows, total = [], 0.0
        for name in self.active:
            a = cfg.agent(name)
            if a.backend == "lexicon":
                continue
            n = calls.get(name, 0) + extra.get(name, 0)
            p = self.state.get("pilot", {}).get(name, {})
            tin, tout = p.get("tokens_in_per_call", 450), p.get("tokens_out_per_call", 70)
            usd = n * (tin * a.price_in + tout * a.price_out) / 1e6
            total += usd
            rows.append({"agent": name, "model": a.model, "planned_calls": n, "tokens_in_per_call": round(tin),
                         "tokens_out_per_call": round(tout), "est_usd": round(usd, 2),
                         "price_known": a.price_in > 0 or a.backend == "mock"})
        return pd.DataFrame(rows), total

    def stage_budget(self) -> None:
        """Estimate cost from pilot-measured tokens; if over budget, apply the pre-registered trims in order."""
        cfg = self.cfg
        panel, _, splits = self.market()
        items = build_items(cfg, panel, splits, cfg.seed, self.news())
        df, total = self._estimate(items, splits)
        trims_done = []
        for t in cfg.budget_trim:
            if total <= cfg.budget_usd or self.args.force_budget:
                break
            name = t["agent"]
            if name not in self.active:
                continue
            if t["action"] == "drop":
                self.state["active"] = [a for a in self.active if a != name]
                self.state.setdefault("dropped", {})[name] = "budget trim"
            else:
                self.override(name, max_dates_per_split=int(t["value"]))
            trims_done.append(t)
            df, new_total = self._estimate(items, splits)
            log.warning("Budget trim %s: $%.2f -> $%.2f", t, total, new_total)
            total = new_total
        df.to_csv(self.dir / "budget.csv", index=False)
        print(df.to_string(index=False))
        log.info("Estimated total API cost: $%.2f (budget $%.2f)", total, cfg.budget_usd)
        self.state["budget"] = {"est_usd": total, "planned_calls": int(df["planned_calls"].sum()) if len(df) else 0,
                                "trims_applied": trims_done}
        if total > cfg.budget_usd and not self.args.force_budget:
            raise FatalError(f"Estimated ${total:.2f} still exceeds budget_usd ${cfg.budget_usd:.2f} after all trims.")

    def _prereg_hash(self) -> str:
        h = hashlib.sha256()
        for p in [ROOT / "docs" / "PREREGISTRATION.md", ROOT / "cora" / "analysis.py",
                  ROOT / "cora" / "stats.py", ROOT / "cora" / "calibration.py",
                  ROOT / "cora" / "detector.py", ROOT / "cora" / "simulator.py", self.cfg_path]:
            h.update(Path(p).read_bytes())
        return h.hexdigest()

    def stage_freeze(self) -> None:
        lock = self.dir / "prereg.lock"
        cur = self._prereg_hash()
        if lock.exists():
            old = json.loads(lock.read_text())["sha256"]
            if old != cur and not self.args.unfreeze:
                raise FatalError("Pre-registration, analysis code or config changed after freezing. Revert, or pass "
                                 "--unfreeze and report the deviation in the paper.")
        atomic_write_text(json.dumps({
            "sha256": cur,
            "frozen_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "files": ["docs/PREREGISTRATION.md", "cora/analysis.py", "cora/stats.py", "cora/calibration.py",
                      "cora/detector.py", "cora/simulator.py", str(self.cfg_path)],
        }), lock)
        is_mock = any(a.backend == "mock" or a.model.startswith("fake") for a in self.cfg.agents)
        try:
            if not is_mock and Path(self.cfg_path).resolve().is_relative_to(ROOT.resolve()):
                if subprocess.call(["git", "rev-parse"], cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) == 0:
                    subprocess.call(["git", "add", "docs/PREREGISTRATION.md", "cora/analysis.py", str(self.cfg_path)], cwd=ROOT)
                    subprocess.call(["git", "commit", "-m", f"Freeze pre-registration for {self.cfg.name}", "--allow-empty"],
                                    cwd=ROOT, stdout=subprocess.DEVNULL)
        except Exception:
            pass
        log.info("Pre-registration frozen: %s", cur[:16])

    def stage_main(self) -> None:
        cfg = self.cfg
        if (self.dir / "prereg.lock").exists():
            if json.loads((self.dir / "prereg.lock").read_text())["sha256"] != self._prereg_hash() and not self.args.unfreeze:
                raise FatalError("Frozen files changed since the freeze stage (see prereg.lock).")
        panel, daily, splits = self.market()
        pairs_dir = self.dir / "pairs"
        pairs_dir.mkdir(exist_ok=True)
        usage = self.state.get("usage", {})
        for seed in cfg.seeds:
            set_seed(seed)
            pred_path = self.dir / f"predictions_seed{seed}.csv.gz"
            if not pred_path.exists():
                self.status("main", "calling models", seed=seed)
                preds, _, u = run_seed(cfg, seed, self.active, panel, splits, self.cache_path, self.news())
                preds.to_csv(pred_path, index=False)
                usage[f"seed{seed}"] = u
                self.state["usage"] = usage
                self.save()
        jobs = []
        for seed in cfg.seeds:
            pred_path = self.dir / f"predictions_seed{seed}.csv.gz"
            agents_in = pd.read_csv(pred_path, usecols=["track", "agent"]).drop_duplicates()
            robust = next((a.name for a in cfg.agents if a.prompt_variant == "robust" and a.name in set(agents_in["agent"])), None)
            for track in cfg.enabled_tracks():
                for agent in sorted(set(agents_in[agents_in["track"] == track]["agent"]) - {cfg.lexicon_name()}):
                    out = pairs_dir / f"seed{seed}_{track}_{agent}.pkl"
                    if not out.exists():
                        jobs.append((str(pred_path), track, agent, robust if agent == cfg.primary_agent else None,
                                     str(self.cfg_path), str(out)))
        if not jobs:
            return
        n_jobs = self.args.jobs or max(1, min(4, (os.cpu_count() or 2) - 1))
        log.info("Analysing %d (seed, track, agent) combinations with %d processes", len(jobs), n_jobs)
        if n_jobs == 1:
            for j in jobs:
                _analyse_job(j)
        else:
            import multiprocessing as mp
            from concurrent.futures import ProcessPoolExecutor, as_completed

            with ProcessPoolExecutor(max_workers=n_jobs, mp_context=mp.get_context("spawn")) as ex:
                futs = {ex.submit(_analyse_job, j): j for j in jobs}
                for k, f in enumerate(as_completed(futs), 1):
                    f.result()
                    log.info("Analysis %d/%d done: %s", k, len(jobs), Path(futs[f][5]).name)
                    self.status("main", "analysing", analyses_done=k, analyses_total=len(jobs))

    @staticmethod
    def _check_study(agent, what: str, parse_rate: float | None = None, min_parse_rate: float = 0.90) -> None:  # noqa: ANN001
        """Abort before writing study CSVs if API calls failed (e.g. out of credits) or parse rate collapsed."""
        u = agent.usage.as_dict()
        fresh = max(1, u["calls"] - u["cached"])
        if getattr(agent, "quota_error", False) or u["failed"] > max(5, 0.02 * fresh):
            tag = "OUT_OF_CREDITS " if getattr(agent, "quota_error", False) else ""
            raise RuntimeError(f"{tag}{what} ({agent.name}): {u['failed']} of {fresh} API calls failed. "
                               "Successful calls are cached; top up credits and re-run.")
        if parse_rate is not None and pd.notna(parse_rate) and parse_rate < min_parse_rate:
            raise RuntimeError(f"{what} ({agent.name}): valid parse rate {parse_rate:.3f} < {min_parse_rate:.2f}; "
                               "refusing to write incomplete study CSV.")

    def stage_studies(self) -> None:
        cfg = self.cfg
        panel, _, splits = self.market()
        sdir = self.dir / "studies"
        sdir.mkdir(exist_ok=True)
        items = build_items(cfg, panel, splits, cfg.seed, self.news())
        cache = ResponseCache(self.cache_path)
        study_usage = self.state.setdefault("usage_studies", {})
        if cfg.studies.memorization_probe and not (sdir / "memorisation.csv").exists():
            names = cfg.studies.probe_agents or [a.name for a in cfg.llm_agents() if a.role == "main"]
            frames = []
            for n in names:
                if n in self.active and cfg.agent(n).backend in {"openai_compat", "mock"}:
                    ag = build_agent(cfg.agent(n), cache, cfg.seed)
                    df_m = studies.memorisation_probe(ag, items, cfg)
                    pr = float(df_m["parse_rate"].min()) if len(df_m) else None
                    self._check_study(ag, "memorisation_probe", parse_rate=pr, min_parse_rate=cfg.min_parse_rate)
                    study_usage[f"memorisation/{n}"] = ag.usage.as_dict()
                    frames.append(df_m)
            if frames:
                atomic_write_text(pd.concat(frames).to_csv(index=False), sdir / "memorisation.csv")
        if cfg.studies.judge_baseline and not (sdir / "judge_auroc.csv").exists():
            agent = build_agent(cfg.agent(cfg.primary_agent), cache, cfg.seed)
            scores = studies.judge_baseline(agent, items, splits, cfg)
            pr = float(scores["score"].notna().mean()) if len(scores) else None
            self._check_study(agent, "judge_baseline", parse_rate=pr, min_parse_rate=cfg.min_parse_rate)
            study_usage[f"judge_baseline/{agent.name}"] = agent.usage.as_dict()
            atomic_write_text(scores.to_csv(index=False), sdir / "judge_scores.csv")
            atomic_write_text(studies.judge_auroc(scores, cfg).to_csv(index=False), sdir / "judge_auroc.csv")
        if cfg.studies.corruption_audit and not (sdir / "corruption_audit.csv").exists():
            judge = build_agent(cfg.agent(cfg.studies.audit_judge or cfg.primary_agent), cache, cfg.seed)
            audit, sheet = studies.corruption_audit(judge, items, cfg)
            pr = float(audit["parse_rate"].min()) if len(audit) else None
            self._check_study(judge, "corruption_audit", parse_rate=pr, min_parse_rate=cfg.min_parse_rate)
            study_usage[f"corruption_audit/{judge.name}"] = judge.usage.as_dict()
            atomic_write_text(audit.to_csv(index=False), sdir / "corruption_audit.csv")
            atomic_write_text(sheet.to_csv(index=False), sdir / "human_audit_sheet.csv")
            log.info("Human audit sheet: %s (fill the 0/1 columns, save as data/human_audit_filled.csv)",
                     sdir / "human_audit_sheet.csv")
        filled = ROOT / "data" / "human_audit_filled.csv"
        if filled.exists():
            atomic_write_text(studies.score_human_audit(str(filled)).to_csv(index=False), sdir / "human_audit.csv")

    def stage_aggregate(self) -> None:
        cfg = self.cfg
        pairs = [pickle.loads(p.read_bytes()) for p in sorted((self.dir / "pairs").glob("*.pkl"))]
        if not pairs:
            raise FatalError("No analysed results found; run the main stage first.")
        sdir = self.dir / "studies"
        st = {p.stem: pd.read_csv(p) for p in sdir.glob("*.csv") if p.stem not in {"judge_scores", "human_audit_sheet"}}
        llm_names = {a.name for a in cfg.llm_agents()}
        usage_total = {"calls": 0, "cached": 0, "tokens_in": 0, "tokens_out": 0}
        usage_local = {"calls": 0}
        for seed_u in self.state.get("usage", {}).values():
            for name, u in seed_u.items():
                if name in llm_names:
                    for k in usage_total:
                        usage_total[k] += u.get(k, 0)
                else:
                    usage_local["calls"] += u.get("calls", 0)
        n_pred = 0
        n_llm_pred = 0
        for p in self.dir.glob("predictions_seed*.csv.gz"):
            df_p = pd.read_csv(p, usecols=["agent"])
            n_pred += len(df_p)
            n_llm_pred += int(df_p["agent"].isin(llm_names).sum())
        meta = {"run_id": cfg.name, "config": str(self.cfg_path), "seeds": cfg.seeds, "price_source": cfg.data.source,
                "agents_run": self.active, "agents_skipped": self.state.get("skipped", []),
                "usage_total": usage_total, "usage_local": usage_local,
                "usage_studies": self.state.get("usage_studies", {}),
                "n_predictions": n_pred, "n_llm_predictions": n_llm_pred, "primary_agent": cfg.primary_agent,
                "offline_mock": any(cfg.agent(a).backend == "mock" or cfg.agent(a).model.startswith("fake")
                                    for a in self.active),
                "prereg": json.loads((self.dir / "prereg.lock").read_text()) if (self.dir / "prereg.lock").exists() else None}
        report.write_all(pairs, st, meta, self.dir / "final", cfg.primary_agent, cfg.seeds[0])
        atomic_write_text(yaml.safe_dump(cfg.to_dict(), sort_keys=False), self.dir / "final" / "config.yaml")

    def stage_paper(self) -> None:
        """Compile paper inside an isolated per-run build directory (never clobbers shared paper/generated/)."""
        final, paper_src = self.dir / "final", ROOT / "paper"
        if not paper_src.exists():
            log.info("Skipping paper stage: %s not present (code-only distribution).", paper_src)
            return
        build = self.dir / "paper_build"
        if build.exists():
            shutil.rmtree(build)
        shutil.copytree(paper_src, build, ignore=shutil.ignore_patterns("generated", "*.pdf", "*.aux", "*.log", "*.bbl", "*.blg", "*.out"))
        gen = build / "generated"
        gen.mkdir(parents=True, exist_ok=True)
        shutil.copy(final / "macros.tex", gen / "macros.tex")
        for f in list((final / "tables").glob("*.tex")) + list((final / "figures").glob("*.pdf")):
            shutil.copy(f, gen / f.name)
        targets = [("main_acl", "paper_acl.pdf"), ("main", "paper_iclr.pdf")]
        for tex, out in targets:
            pdf = build / f"{tex}.pdf"
            pdf.unlink(missing_ok=True)
            if shutil.which("pdflatex") and shutil.which("bibtex"):
                for cmd in (["pdflatex", "-interaction=nonstopmode", f"{tex}.tex"], ["bibtex", tex],
                            ["pdflatex", "-interaction=nonstopmode", f"{tex}.tex"],
                            ["pdflatex", "-interaction=nonstopmode", f"{tex}.tex"]):
                    subprocess.call(cmd, cwd=build, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            elif shutil.which("tectonic"):
                subprocess.call(["tectonic", "-X", "compile", f"{tex}.tex"], cwd=build, stdout=subprocess.DEVNULL,
                                stderr=subprocess.DEVNULL)
            if pdf.exists():
                shutil.copy(pdf, final / out)
                log.info("Paper compiled: %s", final / out)
            else:
                log.warning("Could not compile %s.tex (no LaTeX?). Sources are ready in %s.", tex, build)

    def stage_citations(self) -> None:
        bib = ROOT / "paper" / "refs.bib"
        is_offline = any(self.cfg.agent(a).backend == "mock" or self.cfg.agent(a).model.startswith("fake")
                         for a in self.active)
        if is_offline or not bib.exists():
            log.info("Skipping live citation verification (offline=%s, bib_exists=%s).", is_offline, bib.exists())
            return
        rc = subprocess.call([sys.executable, str(ROOT / "scripts" / "verify_citations.py"), "--bib",
                              str(bib), "--out", str(self.dir / "final" / "citation_report.csv")])
        if rc != 0:
            log.warning("Citation verification could not complete (network?). Re-run: --redo citations")


def _stage_report(self: Runner) -> None:
    from cora.report import final_report

    final_report(self.dir, self.cfg, self.state)
    log.info("Final report: %s", self.dir / "FINAL_REPORT.md")


Runner.stage_report = _stage_report


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--redo", nargs="*", choices=STAGES, help="re-run these stages even if complete")
    ap.add_argument("--only", choices=STAGES, help="run just this stage")
    ap.add_argument("--skip-tests", action="store_true")
    ap.add_argument("--force-budget", action="store_true")
    ap.add_argument("--unfreeze", action="store_true", help="accept changes to frozen pre-registration files")
    ap.add_argument("--pilot-n", type=int, default=60)
    ap.add_argument("--jobs", type=int, default=0, help="analysis processes (0 = auto)")
    args = ap.parse_args()
    cfg_path = Path(args.config)
    Runner(load_config(cfg_path), cfg_path, args).run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
