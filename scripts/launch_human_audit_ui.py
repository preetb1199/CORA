#!/usr/bin/env python
"""Zero-dependency local browser server for CORA v1.0 blinded human corruption-validity annotation.

Usage:
    python scripts/launch_human_audit_ui.py
    # Opens http://127.0.0.1:8765/annotator.html
    # Auto-saves progress atomically to docs/human_audit/<sample>_filled.csv on every rating change.
    # Never exposes sequestered unblinding key CSVs over HTTP.
"""

from __future__ import annotations

import argparse
import json
import urllib.parse
import webbrowser
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
AUDIT_DIR = ROOT / "docs" / "human_audit"
ALLOWED_FILES = {
    "blinded_audit_sample_105.csv",
    "blinded_audit_expansion_105.csv",
}


class AuditHandler(BaseHTTPRequestHandler):
    def log_message(self, fmt: str, *args) -> None:  # noqa: ANN002
        return  # quiet local server

    def _send(self, code: int, body: bytes, content_type: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path in {"/", "/annotator.html"}:
            html = (AUDIT_DIR / "annotator.html").read_bytes()
            self._send(200, html, "text/html; charset=utf-8")
            return
        if parsed.path == "/api/load":
            qs = urllib.parse.parse_qs(parsed.query)
            fname = qs.get("file", ["blinded_audit_sample_105.csv"])[0]
            if fname not in ALLOWED_FILES:
                self._send(403, b"Forbidden file", "text/plain")
                return
            filled = AUDIT_DIR / fname.replace(".csv", "_filled.csv")
            src = filled if filled.exists() else (AUDIT_DIR / fname)
            if not src.exists():
                self._send(
                    404,
                    f"Blinded CSV {fname} not present (excluded from public repo for FNSPID licensing; use Load CSV).".encode(),
                    "text/plain",
                )
                return
            self._send(200, src.read_bytes(), "text/csv; charset=utf-8")
            return
        self._send(404, b"Not found", "text/plain")

    def do_POST(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path == "/api/save":
            qs = urllib.parse.parse_qs(parsed.query)
            fname = qs.get("file", ["blinded_audit_sample_105.csv"])[0]
            if fname not in ALLOWED_FILES:
                self._send(403, b"Forbidden file", "text/plain")
                return
            length = int(self.headers.get("Content-Length", "0"))
            payload = self.rfile.read(length)
            dest = AUDIT_DIR / fname.replace(".csv", "_filled.csv")
            tmp = dest.with_suffix(".csv.tmp")
            tmp.write_bytes(payload)
            tmp.replace(dest)
            self._send(200, json.dumps({"ok": True, "saved_to": str(dest)}).encode(), "application/json")
            return
        self._send(404, b"Not found", "text/plain")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()
    url = f"http://127.0.0.1:{args.port}/annotator.html"
    srv = HTTPServer(("127.0.0.1", args.port), AuditHandler)
    print(f"CORA Human Audit UI running at {url}")
    print(f"Auto-save folder: {AUDIT_DIR} (<sample>_filled.csv)")
    print("Press Ctrl+C to stop.")
    if not args.no_browser:
        webbrowser.open(url)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
