import argparse
import json
import pickle

import pandas as pd

from cora import report, studies
from cora.agents.base import ResponseCache, build_agent
from cora.analysis import analyse_pair
from cora.experiment import build_items, prepare_market, run_seed


def test_items_respect_splits_and_sweep(tiny_cfg):
    panel, _, splits = prepare_market(tiny_cfg)
    items = build_items(tiny_cfg, panel, splits, 3)
    conds = {(s, b.condition) for s, b in items}
    assert ("calib", "prompt_injection") not in conds and ("test", "prompt_injection") in conds
    assert ("test", "stale_silent@2") in conds and ("stress", "numeric_noise") not in conds
    assert not any("@" in b.condition and b.track == "news" for _, b in items)  # sweep_tracks default: controlled
    assert {b.track for _, b in items} == {"controlled", "news", "generic"}
    gen = [b for s, b in items if b.track == "generic"]
    assert all(b.meta["header"].startswith("Case: one anonymised freight") for b in gen)
    assert not any(s == "stress" for s, b in items if b.track == "generic")
    assert "on time" in gen[0].render()


def test_analysis_and_studies_offline(tiny_cfg, tmp_path):
    panel, daily, splits = prepare_market(tiny_cfg)
    active = [a.name for a in tiny_cfg.agents]
    preds, items, usage = run_seed(tiny_cfg, 3, active, panel, splits, tmp_path / "c.sqlite")
    assert preds["parse_ok"].all() and set(usage) == set(active)
    res = analyse_pair(preds, "controlled", "mock-llm", daily, tiny_cfg, "mock-robust")
    assert set(res["hypotheses"]) == {"H0", "H1", "H2", "H2b", "H3", "H4", "H5"}
    assert 0 <= res["hypotheses"]["H2b"]["lambda"] <= 1 and len(res["shrinkage"])
    assert "shrink" in set(res["loop"]["policy"])
    g = analyse_pair(preds, "generic", "mock-llm", daily, tiny_cfg)
    assert g["hypotheses"]["H4"]["verdict"] == "NOT TESTED" and g["loop"].empty
    gp = preds[(preds["track"] == "generic") & (preds["agent"] == "mock-llm")]
    assert gp["p_ref"].notna().all() and set(gp["label"]) == {0, 1}
    assert {"proposed_gbm", "input_regex", "ablate_-flags"} <= set(res["detection"]["method"])
    assert {"gated_aci", "robust_prompt", "clean_reference"} <= set(res["loop"]["policy"])
    assert len(res["severity"]) and len(res["cutoff"]) == 2
    h4 = res["hypotheses"]["H4"]
    assert 0 <= h4["clean_fpr_aci_mean"] <= 1 and len(h4["d_ann_return"]) == 3
    agent = build_agent(tiny_cfg.agent("mock-llm"), ResponseCache(tmp_path / "c.sqlite"), 3)
    mem = studies.memorisation_probe(agent, items, tiny_cfg)
    assert set(mem["target"]) == {"ticker", "year"}
    scores = studies.judge_baseline(agent, items, splits, tiny_cfg)
    assert len(studies.judge_auroc(scores, tiny_cfg))
    audit, sheet = studies.corruption_audit(agent, items, tiny_cfg)
    assert len(audit) == 21 and {"fluent_0_1", "corruption_as_described_0_1"} <= set(sheet.columns)
    out = tmp_path / "final"
    meta = {"run_id": "t", "seeds": [3], "agents_run": active, "offline_mock": True}
    report.write_all([res], {"memorisation": mem}, meta, out, "mock-llm", 3)
    assert (out / "findings_final.json").exists() and "OFFLINE MOCK" in (out / "macros.tex").read_text()
    assert (out / "tables" / "main_results.tex").exists() and (out / "figures" / "severity_controlled.pdf").exists()


def test_runner_end_to_end(tiny_cfg_path, tmp_path, monkeypatch):
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import run_all

    from cora.config import load_config

    cfg = load_config(tiny_cfg_path)
    monkeypatch.setattr(run_all, "ROOT", run_all.ROOT)
    args = argparse.Namespace(redo=None, only=None, skip_tests=True, force_budget=False, unfreeze=False, pilot_n=20,
                             jobs=2)
    runner = run_all.Runner(cfg, tiny_cfg_path, args)
    for st in ["check", "data", "pilot", "budget", "freeze", "main", "studies", "aggregate"]:
        getattr(runner, f"stage_{st}")()
    final = runner.dir / "final"
    f = json.loads((final / "findings_final.json").read_text())
    assert any(k.startswith("seed4/") for k in f["results"])  # second seed analysed for the primary agent
    assert (runner.dir / "prereg.lock").exists() and (runner.dir / "pilot.json").exists()
    seeds = pd.read_csv(final / "tables" / "seed_robustness.csv")
    assert (seeds["n_seeds"] == 2).all()
    pairs = list((runner.dir / "pairs").glob("*.pkl"))
    assert pickle.loads(pairs[0].read_bytes())["hypotheses"]


def test_provider_grouping():
    from cora.config import AgentConfig
    from cora.experiment import provider_key

    a = AgentConfig(name="a", backend="openai_compat", api_key_env="OPENAI_API_KEY")
    b = AgentConfig(name="b", backend="openai_compat", api_key_env="DEEPSEEK_API_KEY", base_url_env="DEEPSEEK_BASE_URL")
    assert provider_key(a) != provider_key(b) and provider_key(AgentConfig(name="m", backend="mock")) == "local"


def test_budget_trims_and_overrides_persist(tiny_cfg_path, tmp_path):
    import sys
    from pathlib import Path

    import yaml

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import run_all

    from cora.config import load_config

    raw = yaml.safe_load(tiny_cfg_path.read_text())
    raw["budget_usd"] = 0.0001
    for a in raw["agents"]:
        a["price_in"], a["price_out"] = 1.0, 1.0
    raw["budget_trim"] = [{"agent": "mock-robust", "action": "cap_dates", "value": 3},
                          {"agent": "mock-logprob", "action": "drop"}]
    p = tmp_path / "trim.yaml"
    p.write_text(yaml.safe_dump(raw))
    args = argparse.Namespace(redo=None, only=None, skip_tests=True, force_budget=False, unfreeze=False, pilot_n=10, jobs=1)
    r = run_all.Runner(load_config(p), p, args)
    for st in ["check", "data", "pilot"]:
        getattr(r, f"stage_{st}")()
    try:
        r.stage_budget()
    except SystemExit as e:
        assert e.code == 2  # still over budget after all trims -> human decision
    r.save()
    assert "mock-logprob" not in r.state["active"] and r.state["overrides"]["mock-robust"]["max_dates_per_split"] == 3
    r2 = run_all.Runner(load_config(p), p, args)  # restart: overrides re-applied
    assert r2.cfg.agent("mock-robust").max_dates_per_split == 3


def test_dotenv(tmp_path, monkeypatch):
    from cora.utils import load_dotenv

    monkeypatch.delenv("CORA_T1", raising=False)
    monkeypatch.setenv("CORA_T2", "keep")
    (tmp_path / ".env").write_text("# c\nexport CORA_T1='abc'\nCORA_T2=override\nEMPTY=\n")
    assert load_dotenv(tmp_path / ".env") == 1
    import os
    assert os.environ["CORA_T1"] == "abc" and os.environ["CORA_T2"] == "keep"
