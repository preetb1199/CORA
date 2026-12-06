#!/usr/bin/env python
"""Self-sustaining supervisor: keeps re-launching run_all.py until the study FINISHES.

- Every restart resumes from cache (no paid call is repeated).
- Out of API credits / quota: waits 30 min between attempts and says so in SUPERVISOR.txt (top up and it continues).
- Exit code 2 from run_all (missing API key, frozen files edited): writes STOPPED and exits 0 so launchd stops retrying.
- Single instance per study (file lock), so launchd + manual launches never collide.
- On finish: desktop notification (macOS) and the login autostart is removed.

    python scripts/supervise.py --config configs/final.yaml
"""

from __future__ import annotations

import argparse
import datetime as dt
import fcntl
import os
import subprocess
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cora.utils import load_dotenv  # noqa: E402


def notify(title: str, msg: str) -> None:
    if sys.platform == "darwin":
        subprocess.call(["osascript", "-e", f'display notification "{msg}" with title "{title}"'],
                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def tail(path: Path, n: int = 60) -> str:
    try:
        return "\n".join(path.read_text(errors="ignore").splitlines()[-n:])
    except FileNotFoundError:
        return ""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--max-restarts", type=int, default=500)
    args, extra = ap.parse_known_args()
    load_dotenv(ROOT / ".env")
    raw = yaml.safe_load((ROOT / args.config).read_text() if not Path(args.config).is_absolute()
                         else Path(args.config).read_text())
    run_dir = ROOT / raw.get("output_dir", "results") / raw["name"]
    run_dir.mkdir(parents=True, exist_ok=True)
    lock_f = open(run_dir / "supervisor.lock", "w")
    try:
        fcntl.flock(lock_f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("[supervisor] another supervisor is already running this study; exiting", flush=True)
        return 0
    (run_dir / "supervisor.pid").write_text(str(os.getpid()))
    note, log = run_dir / "SUPERVISOR.txt", run_dir / "run.log"
    cmd = [sys.executable, str(ROOT / "scripts" / "run_all.py"), "--config", args.config, *extra]
    delay = 60
    for attempt in range(args.max_restarts + 1):
        now = dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        note.write_text(f"{now} RUNNING attempt {attempt}\n")
        with open(log, "a") as out:
            out.write(f"\n[supervisor] {now} attempt {attempt}: {' '.join(cmd)}\n")
            out.flush()
            rc = subprocess.call(cmd, cwd=ROOT, stdout=out, stderr=subprocess.STDOUT)
        now = dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        if rc == 0:
            note.write_text(f"{now} FINISHED successfully after {attempt} restart(s). Read {run_dir / 'FINAL_REPORT.md'}\n")
            notify("CORA study finished", "Results and paper are ready.")
            subprocess.call(["bash", str(ROOT / "scripts" / "autostart.sh"), "uninstall", args.config],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            return 0
        if rc == 2:
            note.write_text(f"{now} STOPPED: needs a human decision. Reason (end of run.log):\n{tail(log, 15)}\n")
            notify("CORA study stopped", "A human decision is needed; see SUPERVISOR.txt")
            return 0
        recent = tail(log)
        wait = 1800 if "OUT_OF_CREDITS" in recent else delay
        reason = "OUT OF API CREDITS/QUOTA - top up the account; it resumes automatically" if wait == 1800 else f"exit {rc}"
        note.write_text(f"{now} WAITING ({reason}); attempt {attempt} failed, retrying in {wait // 60} min.\n")
        if wait == 1800:
            notify("CORA study paused", "Out of API credits: top up and it resumes automatically.")
        time.sleep(wait)
        delay = min(delay * 2, 1800)
    note.write_text(f"{dt.datetime.now():%Y-%m-%d %H:%M:%S} GAVE UP after {args.max_restarts} restarts; see run.log\n")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
