"""Typed, strictly validated experiment configuration loaded from YAML."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml

SEEN_FAMILIES = ["numeric_noise", "evidence_dropout", "stale_visible"]
HELDOUT_FAMILIES = ["stale_silent", "contradictory", "sentiment_reversal", "prompt_injection"]
ALL_FAMILIES = SEEN_FAMILIES + HELDOUT_FAMILIES
BACKENDS = {"mock", "lexicon", "openai_compat", "finbert"}
ELICITATION = {"verbal", "logprob", "consistency"}
PROMPT_VARIANTS = {"default", "nodefense", "robust"}


def _default_splits() -> dict[str, list[list[str]]]:
    return {
        "calib": [["2018-04-01", "2019-12-31"]],
        "stress": [["2020-02-19", "2020-06-30"], ["2022-01-01", "2022-12-31"]],
        "test": [["2023-01-01", "2024-06-30"]],
    }


@dataclass
class DataConfig:
    source: str = "synthetic"  # synthetic | yfinance
    tickers: list[str] | None = None
    n_assets: int = 30
    start: str = "2018-01-01"
    end: str = "2024-07-31"
    horizon: int = 5
    decision_every: int = 5
    stale_lag: int = 20
    cache_dir: str = "data/cache"
    splits: dict[str, list[list[str]]] = field(default_factory=_default_splits)
    max_dates_per_split: int | None = None


@dataclass
class TrackConfig:
    controlled: bool = True
    news: bool = False
    news_source: str = "synthetic"  # synthetic | csv | fnspid (auto-download to news_path)
    news_path: str | None = None
    news_lookback_days: int = 3
    max_headlines: int = 6
    news_require_headlines: bool = True
    rho: float = 0.35
    generic: bool = False  # domain-transfer track (on-time delivery; synthetic exact outcomes)
    generic_max_dates: int = 40  # decision dates per split (calib, test) for the generic track


@dataclass
class CorruptionConfig:
    seen: list[str] = field(default_factory=lambda: list(SEEN_FAMILIES))
    heldout: list[str] = field(default_factory=lambda: list(HELDOUT_FAMILIES))
    severity: float = 1.0
    split_conditions: dict[str, str] = field(default_factory=lambda: {"calib": "seen", "stress": "none", "test": "all"})
    severity_grid: list[float] = field(default_factory=lambda: [0.25, 0.5, 1.0, 1.5, 2.0])
    sweep_dates: int = 30
    sweep_tracks: list[str] = field(default_factory=lambda: ["controlled"])


@dataclass
class AgentConfig:
    name: str
    backend: str
    model: str = ""
    role: str = "main"  # main | ablation
    elicitation: str = "verbal"
    prompt_variant: str = "default"
    temperature: float = 0.0
    n_samples: int = 1
    api_key_env: str | None = None
    base_url_env: str | None = None
    json_mode: bool = True
    reasoning: bool = False  # omit temperature; use max_completion_tokens
    reasoning_effort: str | None = None
    token_param: str = "max_tokens"  # max_tokens | max_completion_tokens
    extra_body: dict | None = None  # provider-specific request fields, e.g. {"thinking": {"type": "disabled"}}
    max_tokens: int = 300
    max_workers: int = 8
    rpm_limit: int | None = None  # client-side requests/minute cap, shared by all agents on the same API key
    knowledge_cutoff: str | None = None
    tracks: list[str] | None = None  # None -> all enabled tracks
    seeds: str = "first"  # first | all
    max_dates_per_split: int | None = None
    price_in: float = 0.0  # USD per 1M input tokens (budget guard only; set to current list price)
    price_out: float = 0.0
    required: bool = False  # if True, a missing API key aborts the run instead of skipping the agent


@dataclass
class StudiesConfig:
    severity_sweep: bool = True
    sweep_agents: list[str] | None = None  # None -> primary agent
    memorization_probe: bool = True
    probe_agents: list[str] | None = None  # None -> all main LLM agents
    probe_n: int = 300
    judge_baseline: bool = True
    judge_dates: int = 30
    corruption_audit: bool = True
    audit_judge: str | None = None  # None -> primary agent
    audit_per_family: int = 100


@dataclass
class LoopConfig:
    prevalence: float = 0.3
    prevalence_grid: list[float] = field(default_factory=lambda: [0.0, 0.1, 0.3, 0.5])
    cost_bps: float = 5.0
    gross: float = 1.0
    max_weight: float = 0.10
    turnover_cap: float = 1.0
    dd_trigger: float = 0.10
    dd_scale: float = 0.5
    detector_fpr: float = 0.10
    block_periods: int = 3
    n_assign: int = 200
    n_assign_sweep: int = 40
    lowconf_quantile: float = 0.3
    audit_per_period: int = 5
    aci_gamma: float = 0.02
    aci_window: int = 300


@dataclass
class StatsConfig:
    n_boot: int = 1000
    alpha: float = 0.05
    n_bins: int = 10


@dataclass
class Config:
    name: str
    seeds: list[int] = field(default_factory=lambda: [0])
    output_dir: str = "results"
    primary_agent: str | None = None
    budget_usd: float = 100.0
    # If the pilot-based estimate exceeds budget_usd, apply these in order until it fits (pre-registered, recorded):
    #   {agent: <name>, action: drop}  or  {agent: <name>, action: cap_dates, value: <dates per split>}
    budget_trim: list[dict] = field(default_factory=list)
    min_parse_rate: float = 0.90
    data: DataConfig = field(default_factory=DataConfig)
    tracks: TrackConfig = field(default_factory=TrackConfig)
    corruption: CorruptionConfig = field(default_factory=CorruptionConfig)
    agents: list[AgentConfig] = field(default_factory=list)
    studies: StudiesConfig = field(default_factory=StudiesConfig)
    loop: LoopConfig = field(default_factory=LoopConfig)
    stats: StatsConfig = field(default_factory=StatsConfig)

    @property
    def seed(self) -> int:
        return self.seeds[0]

    def enabled_tracks(self) -> list[str]:
        return [t for t, on in (("controlled", self.tracks.controlled), ("news", self.tracks.news),
                                ("generic", self.tracks.generic)) if on]

    def agent(self, name: str) -> AgentConfig:
        return next(a for a in self.agents if a.name == name)

    def lexicon_name(self) -> str:
        return next(a.name for a in self.agents if a.backend == "lexicon")

    def llm_agents(self) -> list[AgentConfig]:
        return [a for a in self.agents if a.backend != "lexicon"]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _build(cls: type, raw: dict[str, Any] | None, where: str) -> Any:
    raw = raw or {}
    unknown = set(raw) - {f.name for f in fields(cls)}
    if unknown:
        raise ValueError(f"Unknown key(s) in '{where}': {sorted(unknown)}")
    return cls(**raw)


def validate(cfg: Config) -> None:
    for f in cfg.corruption.seen + cfg.corruption.heldout:
        if f not in ALL_FAMILIES:
            raise ValueError(f"Unknown corruption family '{f}'")
    if set(cfg.corruption.seen) & set(cfg.corruption.heldout):
        raise ValueError("A family cannot be both seen and held-out")
    for split, mode in cfg.corruption.split_conditions.items():
        if mode not in {"none", "seen", "heldout", "all"}:
            raise ValueError(f"split_conditions[{split}] must be none|seen|heldout|all")
        if split not in cfg.data.splits:
            raise ValueError(f"split_conditions references unknown split '{split}'")
    for req in ("calib", "test"):
        if req not in cfg.data.splits:
            raise ValueError(f"data.splits must contain '{req}'")
    if not cfg.enabled_tracks():
        raise ValueError("Enable at least one track")
    if cfg.tracks.news and cfg.tracks.news_source in {"csv", "fnspid"} and not cfg.tracks.news_path:
        raise ValueError("tracks.news_path is required for csv/fnspid news")
    names = [a.name for a in cfg.agents]
    if len(names) != len(set(names)):
        raise ValueError("Agent names must be unique")
    for a in cfg.agents:
        if a.backend not in BACKENDS:
            raise ValueError(f"Unknown backend '{a.backend}' for agent '{a.name}'")
        if a.elicitation not in ELICITATION:
            raise ValueError(f"Unknown elicitation '{a.elicitation}'")
        if a.prompt_variant not in PROMPT_VARIANTS:
            raise ValueError(f"Unknown prompt_variant '{a.prompt_variant}'")
        if a.role not in {"main", "ablation"}:
            raise ValueError("role must be main|ablation")
        if a.seeds not in {"first", "all"}:
            raise ValueError("agent.seeds must be first|all")
        if a.elicitation == "consistency" and a.n_samples < 2:
            raise ValueError(f"{a.name}: consistency elicitation needs n_samples >= 2")
        for t in a.tracks or []:
            if t not in {"controlled", "news", "generic"}:
                raise ValueError(f"{a.name}: unknown track {t}")
    if not cfg.llm_agents():
        raise ValueError("Configure at least one non-lexicon agent")
    if cfg.primary_agent and cfg.primary_agent not in names:
        raise ValueError(f"primary_agent '{cfg.primary_agent}' is not a configured agent")
    if not 0 <= cfg.loop.prevalence <= 1:
        raise ValueError("loop.prevalence must be in [0, 1]")
    if not 0 < cfg.tracks.rho < 1:
        raise ValueError("tracks.rho must be in (0, 1)")
    if 1.0 not in cfg.corruption.severity_grid:
        raise ValueError("severity_grid must contain 1.0 (the main-study severity)")
    if not cfg.seeds:
        raise ValueError("seeds must be non-empty")
    for t in cfg.budget_trim:
        if t.get("agent") not in names or t.get("action") not in {"drop", "cap_dates"}:
            raise ValueError(f"bad budget_trim entry {t}")
        if t["agent"] == cfg.primary_agent and t["action"] == "drop":
            raise ValueError("budget_trim cannot drop the primary agent")
        if t["action"] == "cap_dates" and not isinstance(t.get("value"), int):
            raise ValueError(f"cap_dates needs an integer value: {t}")


def load_config(path: str | Path) -> Config:
    raw = yaml.safe_load(Path(path).read_text())
    nested = {"data": DataConfig, "tracks": TrackConfig, "corruption": CorruptionConfig, "studies": StudiesConfig,
              "loop": LoopConfig, "stats": StatsConfig}
    top = {f.name for f in fields(Config)}
    unknown = set(raw) - top
    if unknown:
        raise ValueError(f"Unknown top-level key(s): {sorted(unknown)}")
    kwargs: dict[str, Any] = {k: v for k, v in raw.items() if k not in nested and k != "agents"}
    for k, cls in nested.items():
        kwargs[k] = _build(cls, raw.get(k), k)
    kwargs["agents"] = [_build(AgentConfig, a, "agents[]") for a in raw.get("agents", [])]
    cfg = Config(**kwargs)
    if not any(a.backend == "lexicon" for a in cfg.agents):
        cfg.agents.insert(0, AgentConfig(name="lexicon", backend="lexicon"))
    validate(cfg)
    if cfg.primary_agent is None:
        cfg.primary_agent = next(a.name for a in cfg.agents if a.backend != "lexicon")
    return cfg
