import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cora.config import load_config  # noqa: E402
from cora.data.prices import build_panel, synthetic_prices  # noqa: E402
from cora.data.universe import DEFAULT_TICKERS  # noqa: E402

TINY = """
name: tiny
seeds: [3, 4]
output_dir: {tmp}/results
primary_agent: mock-llm
budget_usd: 1
data: {{source: synthetic, n_assets: 6, max_dates_per_split: 12, cache_dir: {tmp}/cache}}
tracks: {{controlled: true, news: true, news_source: synthetic, generic: true, generic_max_dates: 8}}
corruption: {{sweep_dates: 4, severity_grid: [0.5, 1.0, 2.0]}}
agents:
  - {{name: mock-llm, backend: mock, seeds: all, knowledge_cutoff: "2023-06-01"}}
  - {{name: mock-robust, backend: mock, role: ablation, prompt_variant: robust}}
  - {{name: mock-logprob, backend: mock, role: ablation, elicitation: logprob, tracks: [controlled]}}
studies: {{probe_n: 20, judge_dates: 3, audit_per_family: 4}}
loop: {{prevalence_grid: [0.0, 0.3], n_assign: 6, n_assign_sweep: 2}}
stats: {{n_boot: 30}}
"""


@pytest.fixture(scope="session")
def panel_daily():
    prices = synthetic_prices(DEFAULT_TICKERS[:8], "2018-01-01", "2024-07-31", seed=1)
    return build_panel(prices, 5)


@pytest.fixture()
def tiny_cfg_path(tmp_path):
    p = tmp_path / "tiny.yaml"
    p.write_text(TINY.format(tmp=tmp_path))
    return p


@pytest.fixture()
def tiny_cfg(tiny_cfg_path):
    return load_config(tiny_cfg_path)
