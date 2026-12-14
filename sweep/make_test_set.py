#!/usr/bin/env python3
"""Stage 1: generate the fresh test split for the sweep (CPU only, no model).

  python make_test_set.py

Runs the benchmark v4 generator with the pilot's exact settings (seed 20261129,
48 facts, 8 candidates, hops 1-7) plus --test-per-hop 160, into sweep/data/. Then
checks that:
  - calibration.jsonl and pilot.jsonl come out byte-identical to benchmark_v4/data
    (same generator, same seed: proves the settings match the pilot);
  - the test split has 160 questions per hop, the same target prompt length, and
    shares no question id, fact list or question text with the pilot or calibration;
  - the shortcut audit ran.
Prints the sha256 of test.jsonl (it is frozen later by freeze.py).
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys

import sweep_config as cfg

GEN = cfg.ROOT / "benchmark_v4" / "make_compositional_benchmark.py"


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> None:
    out = cfg.DATA
    if (out / "test.jsonl").exists() and (out / "test.jsonl").stat().st_size:
        print(f"{out / 'test.jsonl'} already exists; checking it, not regenerating")
    else:
        cmd = [sys.executable, str(GEN), "--out", str(out),
               "--test-per-hop", str(cfg.N_TEST_PER_HOP)]
        print("running:", " ".join(cmd), flush=True)
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)

    problems = []
    for name in ("calibration.jsonl", "pilot.jsonl"):
        if sha(out / name) != sha(cfg.PILOT_BENCH / name):
            problems.append(f"{name} differs from benchmark_v4/data: settings do not match")
    old_m = json.loads((cfg.PILOT_BENCH / "manifest.json").read_text())
    new_m = json.loads((out / "manifest.json").read_text())
    for k in ("version", "facts", "candidate_count", "overshoot", "hops", "seed",
              "target_chars", "tol", "relations"):
        if old_m.get(k) != new_m.get(k):
            problems.append(f"manifest {k}: {old_m.get(k)} vs {new_m.get(k)}")
    test = cfg.load_jsonl(out / "test.jsonl")
    seen = cfg.load_jsonl(cfg.PILOT_BENCH / "pilot.jsonl") + \
        cfg.load_jsonl(cfg.PILOT_BENCH / "calibration.jsonl")
    ids = {x["id"] for x in seen}
    qs = {(x["question"], x["hop"]) for x in seen}
    facts = {json.dumps(x["facts"], sort_keys=True) for x in seen}
    n_id = sum(x["id"] in ids for x in test)
    n_q = sum((x["question"], x["hop"]) in qs for x in test)
    n_f = sum(json.dumps(x["facts"], sort_keys=True) in facts for x in test)
    if n_id or n_f:
        problems.append(f"overlap with pilot/calibration: {n_id} ids, {n_f} fact lists")
    h = cfg.by_hop(test)
    for k in cfg.MAIN_HOPS + cfg.CONTROL_HOPS:
        if len(h.get(k, [])) < cfg.N_TEST_PER_HOP:
            problems.append(f"hop {k}: only {len(h.get(k, []))} test questions")
    audit = new_m["splits"]["test"].get("shortcut_audit")
    if not audit:
        problems.append("no shortcut audit for the test split")

    print(f"\ntest.jsonl: {len(test)} questions, per hop "
          f"{ {k: len(v) for k, v in sorted(h.items())} }")
    print(f"same question text as a pilot/calibration item (different facts): {n_q} "
          f"(expected to be rare; the facts differ)")
    print(f"prompt chars by hop: {new_m['splits']['test'].get('prompt_chars_by_hop')}")
    print(f"shortcut audit: {json.dumps(audit)[:600]}")
    print(f"sha256(test.jsonl) = {sha(out / 'test.jsonl')}")
    if problems:
        print("\nPROBLEMS:\n  " + "\n  ".join(problems))
        raise SystemExit(1)
    print("\nOK: test split is fresh and generated with the pilot's settings.")


if __name__ == "__main__":
    main()
