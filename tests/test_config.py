from pathlib import Path

import pytest

from cora.config import load_config

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("path", sorted((ROOT / "configs").glob("*.yaml")), ids=lambda p: p.name)
def test_all_configs_load(path):
    cfg = load_config(path)
    assert any(a.backend == "lexicon" for a in cfg.agents) and cfg.primary_agent


def _bad(tmp_path, text):
    p = tmp_path / "bad.yaml"
    p.write_text(text)
    with pytest.raises(ValueError):
        load_config(p)


def test_rejections(tmp_path):
    _bad(tmp_path, "name: x\ndata: {sauce: synthetic}\nagents: [{name: m, backend: mock}]\n")
    _bad(tmp_path, "name: x\ncorruption: {seen: [stale_silent], heldout: [stale_silent]}\nagents: [{name: m, backend: mock}]\n")
    _bad(tmp_path, "name: x\nagents: [{name: lex, backend: lexicon}]\n")
    _bad(tmp_path, "name: x\nagents: [{name: m, backend: mock, elicitation: consistency, n_samples: 1}]\n")
    _bad(tmp_path, "name: x\ncorruption: {severity_grid: [0.5, 2.0]}\nagents: [{name: m, backend: mock}]\n")
    _bad(tmp_path, "name: x\nagents: [{name: m, backend: mock, prompt_variant: shouty}]\n")
