"""Re-score saved step-by-step records with the fixed relation matcher (CPU only).

The old scorer recognised a relation in a step line only by its bare noun
("mentor", "lawyer", ...). Lines written in the benchmark's other phrasings
("is represented by", "rents from", "reports to", ...) got no relation, so a wrong
relation there was scored as wrong_lookup. modal_cot_experiment._rel_in now knows
every phrasing. Only first_error_type can change: which step is first wrong, hops
right, the final answer and everything else depend on names alone. This script
checks that they are unchanged.

    python rescore.py                      # report only, all runs with records
    python rescore.py --write              # also rewrite the records in place
    python rescore.py --write runs/crucial_20261213_012815

With --write, each run's original records are first saved once to
records_scorer_v1.tar.gz in the run folder, and each record keeps its old label
in first_error_type_v1.
"""
from __future__ import annotations

import argparse
import collections
import json
import re
import tarfile
from pathlib import Path

import modal_cot_experiment as ex

HERE = Path(__file__).resolve().parent
CHECK = ("steps_ok", "first_error_k", "n_steps_written", "final_pred", "final_correct")


class _ChunkTok:
    """Stands in for the tokenizer: the saved text split into word chunks, so
    _parse can run on text alone. decode(ids) of a run of chunk ids gives that
    stretch of the text, so the parsed text is exactly the saved text."""

    def __init__(self, text):
        self.chunks = re.findall(r"\s+|\S+", text)

    def decode(self, ids, skip_special_tokens=True):
        return "".join(self.chunks[ids[0]: ids[-1] + 1]) if len(ids) else ""


def items():
    out = {}
    for f in (HERE.parent / "benchmark_v4" / "data").glob("*.jsonl"):
        for line in open(f):
            it = json.loads(line)
            out[it["id"]] = it
    return out


def rescore(rec, item):
    """New first_error_type for one record, plus a list of fields that differ
    from the saved ones (should be empty)."""
    tok = _ChunkTok(rec["cot_text"])
    sc = ex._parse(tok, item, list(range(len(tok.chunks))))
    diff = [k for k in CHECK if k in rec and sc[k] != rec[k]]
    return sc["first_error_type"], diff


def apply(records, its=None):
    """Re-label records in memory (for analysis code). Idempotent."""
    its = its or items()
    for r in records:
        if r.get("cot_text") and r.get("id") in its and not r.get("skipped"):
            if "first_error_type_v1" not in r:
                r["first_error_type_v1"] = r.get("first_error_type")
            r["first_error_type"], _ = rescore(r, its[r["id"]])
    return records


def record_files(run):
    fs = sorted((run / "records").glob("*.jsonl"))
    if (run / "records.jsonl").exists():
        fs.append(run / "records.jsonl")
    return fs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="*")
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()
    runs = [Path(r) for r in a.runs] or sorted(p for p in (HERE / "runs").iterdir()
                                                if p.is_dir() and record_files(p))
    its = items()
    for run in runs:
        files = record_files(run)
        trans = collections.Counter()
        by_cond = collections.defaultdict(lambda: [collections.Counter(), collections.Counter()])
        n = n_chg = 0
        bad = []
        new_lines = {}
        for f in files:
            out = []
            for line in open(f):
                r = json.loads(line)
                if r.get("cot_text") and r.get("id") in its and not r.get("skipped"):
                    old = r.get("first_error_type_v1", r.get("first_error_type"))
                    new, diff = rescore(r, its[r["id"]])
                    if diff:
                        bad.append((r["id"], r.get("cond"), diff))
                    n += 1
                    n_chg += old != new
                    trans[(old, new)] += old != new
                    c = r.get("cond", r.get("group", "all"))
                    by_cond[c][0][old] += 1
                    by_cond[c][1][new] += 1
                    r["first_error_type_v1"] = old
                    r["first_error_type"] = new
                out.append(json.dumps(r))
            new_lines[f] = out
        print(f"\n=== {run.name}: {n} records, {n_chg} labels changed, "
              f"{len(bad)} with other fields different")
        for (o, nw), k in trans.most_common():
            if k:
                print(f"   {o} -> {nw}: {k}")
        for x in bad[:5]:
            print("   DIFF", x)
        if a.write and n and not bad:
            bk = run / "records_scorer_v1.tar.gz"
            if not bk.exists():
                with tarfile.open(bk, "w:gz") as tf:
                    for f in files:
                        tf.add(f, arcname=str(f.relative_to(run)))
            for f, out in new_lines.items():
                f.write_text("\n".join(out) + "\n")
            print(f"   written (backup {bk.name})")
        elif a.write and bad:
            print("   NOT written: other fields differ, check first")


if __name__ == "__main__":
    main()
