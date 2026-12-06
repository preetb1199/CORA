#!/usr/bin/env python
"""Print a one-screen progress report: python scripts/status.py --config configs/final.yaml"""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    a = ap.parse_args()
    raw = yaml.safe_load(Path(a.config).read_text())
    d = ROOT / raw.get("output_dir", "results") / raw["name"]
    for name in ["STATUS.json", "SUPERVISOR.txt"]:
        if (d / name).exists():
            print(f"--- {name}\n{(d / name).read_text().strip()}")
    pid = d / "supervisor.pid"
    if pid.exists():
        try:
            os.kill(int(pid.read_text()), 0)
            print(f"--- process {pid.read_text().strip()} is RUNNING")
        except OSError:
            print("--- process is NOT running")
    cache = ROOT / raw.get("data", {}).get("cache_dir", "data/cache") / "responses.sqlite"
    if cache.exists():
        n = sqlite3.connect(str(cache)).execute("SELECT COUNT(*) FROM cache").fetchone()[0]
        print(f"--- cached model responses: {n:,}")
    if (d / "budget.csv").exists():
        print(f"--- budget estimate\n{(d / 'budget.csv').read_text().strip()}")
    st = d / "state.json"
    if st.exists():
        s = json.loads(st.read_text())
        print(f"--- stages done: {s.get('done')}\n--- timings (s): {s.get('timings_s')}")
    log = d / "run.log"
    if log.exists():
        print("--- last log lines")
        print("\n".join(log.read_text(errors="ignore").splitlines()[-12:]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
