#!/usr/bin/env python
"""One-command offline reproduction of all corrected CORA v1.0 tables, figures, and sensitivity analyses.

Delegates to `scripts/reanalyze_historical_v1.py`, reading untouched historical predictions from
`results/final/` and writing corrected artifacts to `results/final_v1_corrected/` with zero API calls.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from reanalyze_historical_v1 import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
