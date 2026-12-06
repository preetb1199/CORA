#!/usr/bin/env python
"""Prepare the real-news track: filter a large news CSV (e.g. FNSPID) to the 30-stock universe and study window.

  # automatic: download FNSPID from the Hugging Face Hub (dataset Zihan1004/FNSPID) and filter
  python scripts/prepare_news.py --download --output data/news/fnspid_30.csv
  # manual: any CSV with date/ticker/headline-like columns
  python scripts/prepare_news.py --input <csv> --output data/news/fnspid_30.csv

FNSPID: Dong, Fan & Peng (KDD 2024). Check the dataset card for its licence before redistributing derived text.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cora.data.news import load_news_csv  # noqa: E402
from cora.data.universe import DEFAULT_TICKERS  # noqa: E402

REPO = "Zihan1004/FNSPID"


def download(raw_dir: Path) -> Path:
    try:
        from huggingface_hub import HfApi, hf_hub_download
    except ImportError as e:
        raise SystemExit("pip install huggingface_hub  (needed for --download)") from e
    files = HfApi().list_repo_files(REPO, repo_type="dataset")
    csvs = [f for f in files if f.lower().endswith(".csv") and "news" in f.lower()]
    if not csvs:
        raise SystemExit(f"No news CSV found in {REPO}; files: {files[:20]}")
    pick = next((f for f in csvs if "nasdaq" in f.lower()), None) or next((f for f in csvs if "all" in f.lower()), csvs[0])
    print(f"Downloading {REPO}/{pick} (large; resumable) ...")
    return Path(hf_hub_download(REPO, pick, repo_type="dataset", local_dir=str(raw_dir)))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input")
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--raw-dir", default="data/raw/fnspid")
    ap.add_argument("--output", default="data/news/fnspid_30.csv")
    ap.add_argument("--start", default="2018-01-01")
    ap.add_argument("--end", default="2024-07-31")
    args = ap.parse_args()
    if not args.input and not args.download:
        ap.error("pass --input <csv> or --download")
    src = Path(args.input) if args.input else download(Path(args.raw_dir))
    news = load_news_csv(src, DEFAULT_TICKERS, args.start, args.end)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    news.to_csv(args.output, index=False)
    cov = news.groupby("ticker").size().sort_values()
    print(f"Wrote {len(news):,} headlines for {news['ticker'].nunique()} tickers "
          f"({news['date'].min().date()}..{news['date'].max().date()}) -> {args.output}")
    print("Lowest-coverage tickers:\n" + cov.head(8).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
