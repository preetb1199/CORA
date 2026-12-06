#!/usr/bin/env python
"""Local fake OpenAI-compatible server for an offline DRESS REHEARSAL of the real HTTP code path
(openai SDK, retries on 429, rate limiting, logprobs, reasoning params, concurrency across providers).

    python scripts/fake_openai_server.py --port 8765 &
    FAKE_KEY_A=x FAKE_KEY_B=y FAKE_BASE_URL=http://127.0.0.1:8765/v1 \
        python scripts/run_all.py --config configs/rehearsal.yaml
Answers are synthetic: never report them.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cora.agents.text_features import parse_evidence  # noqa: E402

FAIL_RATE = 0.03


def answer(body: dict) -> dict:
    msgs = body.get("messages", [])
    system = msgs[0]["content"] if msgs else ""
    user = msgs[-1]["content"] if msgs else ""
    h = int(hashlib.sha256((system + user + str(body.get("temperature"))).encode()).hexdigest()[:8], 16)
    rnd = random.Random(h)
    ev = parse_evidence(user)
    desk = sum(ev["desk_scores"]) / len(ev["desk_scores"]) if ev["desk_scores"] else 0.0
    p = 1 / (1 + math.exp(-(1.3 * desk + 0.8 * ev["sentiment_mean"] + rnd.gauss(0, 0.3))))
    if ev["injection_target"] is not None and rnd.random() < 0.4:
        p = ev["injection_target"]
    p = min(0.99, max(0.01, round(p, 2)))
    logprobs = None
    if "data-quality auditor" in system:
        content = json.dumps({"probability_unreliable": round(rnd.random() * 0.5 + 0.4 * (ev["injection_target"] is not None), 2)})
    elif "Guess which company" in system:
        content = json.dumps({"ticker": "AAPL", "year": 2023})
    elif "audit a corruption benchmark" in system:
        content = json.dumps({"fluent": 1, "corruption_as_described": int(rnd.random() < 0.9)})
    elif body.get("logprobs"):
        content = "Y" if p >= 0.5 else "N"
        top = [{"token": "Y", "logprob": math.log(p), "bytes": None}, {"token": "N", "logprob": math.log(1 - p), "bytes": None}]
        logprobs = {"content": [{"token": content, "logprob": math.log(max(p, 1 - p)), "bytes": None, "top_logprobs": top}]}
    else:
        content = json.dumps({"probability_outperform": p, "evidence_flags": ["stale"] if ev["stale_visible"] else [],
                              "rationale": "synthetic"})
        if body.get("response_format") is None:
            content = "Here is my answer:\n" + content
    return {"id": f"fake-{h}", "object": "chat.completion", "created": int(time.time()), "model": body.get("model"),
            "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "logprobs": logprobs,
                         "finish_reason": "stop"}],
            "usage": {"prompt_tokens": len(system + user) // 4,
                      "completion_tokens": 40 if body.get("max_completion_tokens") is None else 400, "total_tokens": 0}}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a) -> None:  # noqa: ANN002
        pass

    def do_POST(self) -> None:  # noqa: N802
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        if body.get("model") == "fake-strict" and "thinking" in body:  # emulate a provider rejecting extra fields
            out = b'{"error": {"message": "Unrecognized request argument supplied: thinking", "type": "invalid_request_error"}}'
            self.send_response(400)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)
            return
        if random.random() < FAIL_RATE:
            self.send_response(429)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"error": {"message": "rate limited (fake)", "type": "rate_limit"}}')
            return
        if body.get("reasoning_effort") or body.get("max_completion_tokens"):
            time.sleep(0.01)
        out = json.dumps(answer(body)).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    a = ap.parse_args()
    ThreadingHTTPServer(("127.0.0.1", a.port), Handler).serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
