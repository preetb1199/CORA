.PHONY: install test smoke rehearsal full minimal
install: ; pip install -e ".[dev]"
test: ; ruff check cora scripts tests && pytest -q
smoke: ; python scripts/run_all.py --config configs/smoke.yaml --skip-tests
rehearsal: ; python scripts/fake_openai_server.py --port 8765 & SERVER_PID=$$!; sleep 1; FAKE_KEY_A=test-a FAKE_KEY_B=test-b FAKE_BASE_URL=http://127.0.0.1:8765/v1 python scripts/run_all.py --config configs/rehearsal.yaml --skip-tests; RC=$$?; kill $$SERVER_PID 2>/dev/null || true; exit $$RC
minimal: ; python scripts/run_all.py --config configs/minimal.yaml
full: ; python scripts/run_all.py --config configs/full.yaml
