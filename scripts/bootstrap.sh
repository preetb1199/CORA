#!/usr/bin/env bash
# ONE command for an unattended study:  bash scripts/bootstrap.sh [configs/final.yaml]
# Needs only a filled .env (OPENAI_API_KEY, DEEPSEEK_API_KEY). It: relocates the project out of macOS-protected
# folders, gets Python >= 3.10 (installs uv if needed), installs dependencies, runs tests + offline smoke + a dress
# rehearsal of the real API path, then installs a reboot-proof background job that runs the study to completion.
set -euo pipefail
CONFIG="${1:-configs/final.yaml}"
cd "$(dirname "$0")/.."
HERE="$(pwd)"
say() { printf '\n==> %s\n' "$*"; }

# 0. macOS: background jobs cannot read ~/Desktop, ~/Documents, ~/Downloads or iCloud folders (privacy protection).
if [[ "$(uname)" == "Darwin" ]]; then
  case "$HERE" in
    "$HOME/Desktop"*|"$HOME/Documents"*|"$HOME/Downloads"*|"$HOME/Library/Mobile Documents"*)
      DEST="$HOME/cora-study"
      say "Moving project to $DEST (macOS blocks background jobs in $HERE)"
      mkdir -p "$DEST"
      rsync -a --exclude .venv "$HERE/" "$DEST/"
      exec bash "$DEST/scripts/bootstrap.sh" "$CONFIG" ;;
  esac
fi

# 1. Python >= 3.10
say "Finding Python >= 3.10"
PYBIN=""
for c in python3.12 python3.11 python3.10 python3; do
  if command -v "$c" >/dev/null 2>&1 && "$c" -c 'import sys; sys.exit(0 if (3,10) <= sys.version_info[:2] <= (3,12) else 1)'; then
    PYBIN="$(command -v "$c")"; break
  fi
done
if [[ ! -x .venv/bin/python ]]; then
  if [[ -n "$PYBIN" ]]; then
    "$PYBIN" -m venv .venv
  else
    say "No suitable Python found: installing uv (user-level, no sudo) and Python 3.11"
    if ! command -v uv >/dev/null 2>&1; then curl -LsSf https://astral.sh/uv/install.sh | sh; export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"; fi
    uv python install 3.11
    uv venv --seed --python 3.11 .venv
  fi
fi
# shellcheck disable=SC1091
source .venv/bin/activate
python -m ensurepip --upgrade >/dev/null 2>&1 || true
say "Installing dependencies"
python -m pip install --upgrade pip -q
python -m pip install -e ".[dev]" -q

# 2. API keys (never printed)
say "Checking API keys in .env"
python - "$CONFIG" <<'PY'
import os, sys
sys.path.insert(0, ".")
from cora.utils import load_dotenv
from cora.config import load_config
load_dotenv(".env")
cfg = load_config(sys.argv[1])
need = sorted({a.api_key_env for a in cfg.agents if a.backend == "openai_compat" and a.required})
missing = [k for k in need if not os.environ.get(k)]
print({k: ("set" if os.environ.get(k) else "MISSING") for k in need})
if missing:
    sys.exit(f"Missing keys in .env: {missing}")
PY
chmod 600 .env 2>/dev/null || true

# 3. Optional LaTeX (tectonic: single binary, no sudo). Failure here is not fatal.
if ! command -v pdflatex >/dev/null 2>&1 && ! command -v tectonic >/dev/null 2>&1; then
  say "Installing tectonic (LaTeX) for the paper PDF (optional)"
  mkdir -p .tools/bin
  if command -v brew >/dev/null 2>&1; then brew install tectonic >/dev/null 2>&1 || true; fi
  if ! command -v tectonic >/dev/null 2>&1; then
    (cd .tools/bin && curl --proto '=https' --tlsv1.2 -fsSL https://drop-sh.fullyjustified.net | sh) >/dev/null 2>&1 \
      || echo "   (tectonic unavailable: the paper sources will still be generated; compile on Overleaf)"
  fi
fi

# 4. Tests, offline smoke, dress rehearsal of the real HTTP path
say "Running unit tests"
python -m pytest -q
say "Offline smoke run (mock agents)"
python scripts/run_all.py --config configs/smoke.yaml --skip-tests > results_smoke.log 2>&1 || { tail -40 results_smoke.log; exit 1; }
say "Dress rehearsal against a local fake OpenAI-compatible server"
PORT=$(python -c "import socket; s=socket.socket(); s.bind(('127.0.0.1', 0)); print(s.getsockname()[1])")
python scripts/fake_openai_server.py --port "$PORT" & FAKE_PID=$!
sleep 2
FAKE_KEY_A=a FAKE_KEY_B=b FAKE_BASE_URL="http://127.0.0.1:$PORT/v1" \
  python scripts/run_all.py --config configs/rehearsal.yaml --skip-tests > results_rehearsal.log 2>&1 \
  || { kill "$FAKE_PID" 2>/dev/null; tail -40 results_rehearsal.log; exit 1; }
kill "$FAKE_PID" 2>/dev/null || true
grep -q "All stages complete" results_rehearsal.log && echo "   rehearsal OK"

# 5. Launch the real study as a self-restarting background job
say "Launching the study in the background"
bash scripts/autostart.sh install "$CONFIG"
NAME=$(python -c "import yaml;print(yaml.safe_load(open('$CONFIG'))['name'])")
cat <<MSG

Study running in the background from: $(pwd)
  progress:     source .venv/bin/activate && python scripts/status.py --config $CONFIG
  live log:     tail -f results/$NAME/run.log
  when done:    results/$NAME/FINAL_REPORT.md and results/$NAME/final/
Keep the computer plugged in (lid open on a laptop). After sleep, reboot or crashes it resumes by itself.
MSG
