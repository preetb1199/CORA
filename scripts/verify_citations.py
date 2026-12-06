#!/usr/bin/env python
"""Check every BibTeX entry against Crossref / arXiv: title match, year, authors. Writes a CSV report.

A row with status != 'ok' MUST be fixed by hand before submission (reviewers check references).
"""

from __future__ import annotations

import argparse
import csv
import difflib
import json
import re
import sys
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

UA = {"User-Agent": "cora-citation-check/1.0 (mailto:research@example.org)"}


def _match_brace(text: str, i: int) -> int:
    depth = 0
    for j in range(i, len(text)):
        if text[j] == "{":
            depth += 1
        elif text[j] == "}":
            depth -= 1
            if depth == 0:
                return j
    return len(text) - 1


def parse_bib(text: str) -> list[dict[str, str]]:
    """Brace-matching BibTeX parser (handles one-line and multi-line entries, nested braces)."""
    entries = []
    for m in re.finditer(r"@(\w+)\s*\{", text):
        end = _match_brace(text, m.end() - 1)
        body = text[m.end():end]
        key, _, rest = body.partition(",")
        fields, i = {}, 0
        while True:
            fm = re.compile(r"(\w+)\s*=\s*\{").search(rest, i)
            if not fm:
                break
            close = _match_brace(rest, fm.end() - 1)
            fields[fm.group(1).lower()] = re.sub(r"[{}]", "", rest[fm.end():close]).strip()
            i = close + 1
        fields.update(key=key.strip(), type=m.group(1).lower())
        entries.append(fields)
    return entries


def _get(url: str) -> bytes:
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=30) as r:
        return r.read()


def sim(a: str, b: str) -> float:
    norm = lambda s: re.sub(r"[^a-z0-9 ]", "", s.lower())  # noqa: E731
    return difflib.SequenceMatcher(None, norm(a), norm(b)).ratio()


def check_arxiv(arxiv_id: str) -> tuple[str, str, str]:
    xml = _get(f"http://export.arxiv.org/api/query?id_list={arxiv_id}")
    root = ET.fromstring(xml)
    ns = {"a": "http://www.w3.org/2005/Atom"}
    e = root.find("a:entry", ns)
    if e is None or e.find("a:title", ns) is None:
        return "", "", ""
    title = " ".join(e.find("a:title", ns).text.split())
    year = e.find("a:published", ns).text[:4]
    authors = "; ".join(a.find("a:name", ns).text for a in e.findall("a:author", ns))
    return title, year, authors


def check_crossref(title: str) -> tuple[str, str, str]:
    q = urllib.parse.urlencode({"query.bibliographic": title, "rows": 3})
    items = json.loads(_get(f"https://api.crossref.org/works?{q}"))["message"]["items"]
    best = max(items, key=lambda it: sim(title, (it.get("title") or [""])[0]), default=None)
    if not best:
        return "", "", ""
    year = str((best.get("issued", {}).get("date-parts") or [[""]])[0][0])
    authors = "; ".join(f"{a.get('given', '')} {a.get('family', '')}".strip() for a in best.get("author", []))
    return (best.get("title") or [""])[0], year, authors


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bib", default="paper/refs.bib")
    ap.add_argument("--out", default="results/citation_report.csv")
    args = ap.parse_args()
    entries = parse_bib(open(args.bib).read())
    rows, failures = [], 0
    for e in entries:
        title, year = e.get("title", ""), e.get("year", "")
        m = re.search(r"(\d{4}\.\d{4,5})", e.get("journal", "") + " " + e.get("eprint", "") + " " + e.get("note", ""))
        try:
            found = check_arxiv(m.group(1)) if m else check_crossref(title)
            if m and not found[0]:
                found = check_crossref(title)
        except Exception as ex:  # network
            found = ("", "", "")
            failures += 1
            print(f"[warn] {e['key']}: lookup failed ({ex})", file=sys.stderr)
        s = sim(title, found[0]) if found[0] else 0.0
        status = "ok" if s > 0.9 and (not year or found[1] in {year, str(int(year) - 1), str(int(year) + 1)}) else (
            "check_title" if s <= 0.9 else "check_year")
        rows.append({"key": e["key"], "status": status, "title_similarity": round(s, 3), "bib_title": title,
                     "found_title": found[0], "bib_year": year, "found_year": found[1], "found_authors": found[2][:300]})
        time.sleep(0.5)
    if not rows:
        print("No BibTeX entries parsed", file=sys.stderr)
        return 1
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    bad = [r for r in rows if r["status"] != "ok"]
    print(f"{len(rows)} entries checked, {len(bad)} need attention -> {args.out}")
    return 1 if failures == len(entries) else 0


if __name__ == "__main__":
    raise SystemExit(main())
