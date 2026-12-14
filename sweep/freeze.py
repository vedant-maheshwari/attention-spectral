#!/usr/bin/env python3
"""Stage 3: freeze the plan, the code, the scorer, the analysis and the test set.

  python freeze.py            write FREEZE.json (refuses if it already exists)
  python freeze.py --check    compare the files with FREEZE.json

Run it after screening and before tiers a and b. modal_sweep.py refuses to start
tier a or b, and sweep_analysis.py marks its report, if any frozen file changed.
Commit FREEZE.json (or send it to the team) before the first test-split answer exists.
"""
from __future__ import annotations

import argparse
import json
import time

import sweep_config as cfg


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--note", default="", help="e.g. which models passed screening")
    a = ap.parse_args()
    if a.check:
        bad = cfg.freeze_problems()
        print("\n".join(bad) if bad else "OK: every frozen file matches FREEZE.json")
        raise SystemExit(1 if bad else 0)
    if cfg.FREEZE.exists():
        raise SystemExit("FREEZE.json already exists. Changing frozen files after freezing "
                         "must be reported as a deviation; delete it only if no test-split "
                         "answer has been generated yet.")
    h = cfg.file_hashes()
    missing = [k for k, v in h.items() if v == "MISSING"]
    if missing:
        raise SystemExit(f"missing: {missing} (run make_test_set.py first?)")
    cfg.FREEZE.write_text(json.dumps({"frozen_at": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
                                      "note": a.note, "sha256": h}, indent=1) + "\n")
    print(f"wrote {cfg.FREEZE}")
    for k, v in h.items():
        print(f"  {v[:16]}  {k}")


if __name__ == "__main__":
    main()
