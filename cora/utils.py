"""Seeding, hashing, logging and run-directory helpers."""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import logging
import platform
import random
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def stable_hash(*parts: Any) -> str:
    """Deterministic SHA-256 over JSON-serialisable parts (stable across processes).

    Dicts are canonicalised with sorted keys so key-order variations produce identical hashes;
    scalars and lists preserve str(p) representation for backward compatibility with cached data/RNGs.
    """
    norm = [json.dumps(p, sort_keys=True, separators=(",", ":"), default=str) if isinstance(p, dict) else str(p)
            for p in parts]
    payload = json.dumps(norm, sort_keys=True).encode()
    return hashlib.sha256(payload).hexdigest()


def rng_for(seed: int, *parts: Any) -> np.random.Generator:
    """Independent, reproducible RNG stream keyed by (seed, parts)."""
    return np.random.default_rng(int(stable_hash(seed, *parts)[:15], 16))


def get_logger(name: str = "cora") -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", "%H:%M:%S"))
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
    return logger


def _git_commit() -> str | None:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        return None


def env_info() -> dict[str, Any]:
    info: dict[str, Any] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "git_commit": _git_commit(),
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
    }
    for pkg in ("numpy", "pandas", "scipy", "sklearn", "matplotlib", "openai", "yfinance", "transformers"):
        try:
            mod = __import__(pkg)
            info[pkg] = getattr(mod, "__version__", "unknown")
        except Exception:
            info[pkg] = None
    return info


def make_run_dir(output_dir: str | Path, name: str, config_dict: dict) -> Path:
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    run_id = f"{name}_{stamp}_{stable_hash(config_dict)[:8]}"
    path = Path(output_dir) / run_id
    path.mkdir(parents=True, exist_ok=False)
    (path / "figures").mkdir()
    (path / "tables").mkdir()
    return path


def atomic_write_bytes(data: bytes, path: str | Path) -> None:
    """Atomically write bytes via a sibling temporary file + os.replace."""
    import os
    import tempfile

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=target.parent, prefix=f".{target.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, target)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def atomic_write_text(text: str, path: str | Path, encoding: str = "utf-8") -> None:
    """Atomically write UTF-8 text via sibling temporary file + os.replace."""
    atomic_write_bytes(text.encode(encoding), path)


def write_json(obj: Any, path: str | Path) -> None:
    def default(o: Any) -> Any:
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return None if np.isnan(o) else float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, (np.bool_,)):
            return bool(o)
        return str(o)

    atomic_write_text(json.dumps(obj, indent=2, default=default), path)


def load_dotenv(path: str | Path) -> int:
    """Minimal .env loader (KEY=VALUE lines, # comments). Never overrides variables already set. Returns #loaded."""
    import os

    p = Path(path)
    if not p.exists():
        return 0
    n = 0
    for line in p.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k, v = k.strip().removeprefix("export ").strip(), v.strip().strip('"').strip("'")
        if k and v and k not in os.environ:
            os.environ[k] = v
            n += 1
    return n
