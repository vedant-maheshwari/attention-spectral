#!/usr/bin/env python3
"""Generate a controlled synthetic multi-hop benchmark as JSONL splits.

Each item has exactly `facts` directed mentor edges and exactly `candidates`
answer options, so prompt length and structure are matched across hops.

Design (v3):
  * Entity labels are random fixed-width IDs (E0000-E9999), so the answer
    cannot be read off the label (v1 always answered E{hop:04d}).
  * The target chain continues `overshoot` (>=2) links past the answer, so the
    model must actually count to `hop`; "follow until the chain ends" is wrong.
  * Candidates always include two near-miss nodes from the target chain:
    one link short (hop-1; the start node when hop == 1) and one link too far
    (hop+1). The rest are interior nodes of disconnected distractor chains.
    Each candidate's offset from the correct hop is stored in
    `candidate_offsets`, so errors can be classified as undershoot / overshoot
    / unrelated.
  * Every candidate occurs exactly twice in the prompt (facts + question), so
    a "most frequent entity" heuristic is at chance (v2 leaked here: answer and
    hop-1 node appeared twice, distractor chain ends once).
  * The candidate makeup is identical at every hop.

Usage:
  python make_controlled_hop_benchmark.py --out controlled_benchmark
"""
from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path

N_NEAR_MISS = 2  # hop-1 and hop+1 nodes of the target chain
MIN_DISTRACTOR_LEN = 2  # so each distractor chain has an interior node


def allocate_distractor_lengths(rng: random.Random, edge_count: int,
                                n_chains: int) -> list[int]:
    """Give each distractor chain >=MIN_DISTRACTOR_LEN edges; extras at random."""
    if edge_count < MIN_DISTRACTOR_LEN * n_chains:
        raise ValueError("Not enough edges for the distractor chains")
    lengths = [MIN_DISTRACTOR_LEN] * n_chains
    for _ in range(edge_count - MIN_DISTRACTOR_LEN * n_chains):
        lengths[rng.randrange(n_chains)] += 1
    rng.shuffle(lengths)
    return lengths



def make_item(seed: int, split: str, item_id: int, hop: int,
              facts_count: int, n_candidates: int, overshoot: int) -> dict:
    rng = random.Random(seed)
    if hop < 1:
        raise ValueError("hop must be >= 1")
    if overshoot < 2:
        raise ValueError("overshoot must be >= 2 (hop+1 node must be interior)")
    n_distractors = n_candidates - 1 - N_NEAR_MISS
    if n_distractors < 1:
        raise ValueError("candidates must be >= 4")
    target_len = hop + overshoot
    if facts_count - target_len < MIN_DISTRACTOR_LEN * n_distractors:
        raise ValueError("facts must leave >=2 edges for each distractor chain")

    distractor_lengths = allocate_distractor_lengths(
        rng, facts_count - target_len, n_distractors
    )
    # Each chain of L edges has L+1 nodes; all components are disjoint.
    n_nodes = (target_len + 1) + sum(L + 1 for L in distractor_lengths)
    labels = [f"E{i:04d}" for i in rng.sample(range(10_000), n_nodes)]
    pool = iter(labels)

    target_chain = [next(pool) for _ in range(target_len + 1)]
    edges = list(zip(target_chain[:-1], target_chain[1:]))
    distractor_picks = []
    for length in distractor_lengths:
        nodes = [next(pool) for _ in range(length + 1)]
        edges.extend(zip(nodes[:-1], nodes[1:]))
        # interior node: appears once as mentor and once as mentee
        distractor_picks.append(nodes[rng.randrange(1, length)])

    rng.shuffle(edges)
    start, answer = target_chain[0], target_chain[hop]
    offsets = {answer: 0, target_chain[hop - 1]: -1, target_chain[hop + 1]: +1}
    offsets.update({d: None for d in distractor_picks})
    candidates = list(offsets)
    rng.shuffle(candidates)

    lines = [f"The mentor of {a} is {b}." for a, b in edges]
    prompt = (
        "Facts:\n" + "\n".join(lines) + "\n\n"
        f"Question: Starting from {start}, follow exactly {hop} "
        "mentor links. Who do you reach? Reply with only the entity label.\n"
        "Answer:"
    )
    return {
        "id": f"{split}-h{hop}-{item_id:05d}", "split": split,
        "seed": seed, "hop": hop, "prompt": prompt,
        "answer": answer, "candidates": candidates,
        "candidate_offsets": {c: offsets[c] for c in candidates},
        "facts_count": facts_count, "candidate_count": n_candidates,
        "overshoot": overshoot, "prompt_chars": len(prompt),
        "target_start": start, "target_chain": target_chain,
    }


def validate_item(item: dict) -> None:
    """Re-parse the prompt and check the graph and candidates."""
    edges = []
    facts = item["prompt"].split("Facts:\n", 1)[1].split("\n\nQuestion:", 1)[0]
    for line in facts.splitlines():
        left, right = line.removeprefix("The mentor of ").split(" is ")
        edges.append((left, right.removesuffix(".")))
    assert len(edges) == item["facts_count"], (len(edges), item["facts_count"])
    graph = dict(edges)
    assert len(graph) == len(edges), "a node has two mentors"
    assert len(item["candidates"]) == item["candidate_count"]
    assert len(set(item["candidates"])) == len(item["candidates"])
    assert item["answer"] in item["candidates"]

    # Walk the chain from the start node; it must not loop.
    walk = [item["target_start"]]
    while walk[-1] in graph:
        walk.append(graph[walk[-1]])
        assert len(walk) <= len(edges) + 1, "cycle in graph"
    assert walk == item["target_chain"]
    hop = item["hop"]
    assert walk[hop] == item["answer"]
    assert len(walk) - 1 == hop + item["overshoot"], "chain must overshoot"
    # Near misses are on the chain; everything else is off it.
    for c, off in item["candidate_offsets"].items():
        if off is None:
            assert c not in walk
        else:
            assert walk[hop + off] == c
    # Equal-frequency control: every candidate occurs exactly twice.
    for c in item["candidates"]:
        n = len(re.findall(rf"\b{c}\b", item["prompt"]))
        assert n == 2, f"{item['id']}: {c} occurs {n} times"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="controlled_benchmark")
    p.add_argument("--hops", default="1,2,3,4,5,6,7")
    p.add_argument("--facts", type=int, default=24)
    p.add_argument("--candidates", type=int, default=8)
    p.add_argument("--overshoot", type=int, default=2,
                   help="links the target chain continues past the answer")
    p.add_argument("--calibration-per-hop", type=int, default=64)
    p.add_argument("--pilot-per-hop", type=int, default=40)
    p.add_argument("--test-per-hop", type=int, default=200)
    p.add_argument("--seed", type=int, default=20261126)
    a = p.parse_args()
    hops = [int(x) for x in a.hops.split(",")]
    if len(set(hops)) != len(hops):
        p.error("--hops must not contain duplicates")
    n_distractors = a.candidates - 1 - N_NEAR_MISS
    if a.facts - (max(hops) + a.overshoot) < MIN_DISTRACTOR_LEN * n_distractors:
        p.error("--facts must be >= max(hops) + overshoot + 2*(candidates - 3)")

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    counts = {"calibration": a.calibration_per_hop,
              "pilot": a.pilot_per_hop, "test": a.test_per_hop}
    # Disjoint deterministic seeds make calibration, site-selection pilot,
    # and final test data independent. Do not inspect test until site is frozen.
    split_offsets = {"calibration": 0, "pilot": 1_000_000, "test": 2_000_000}
    summary = {"version": 3, "facts": a.facts, "candidate_count": a.candidates,
               "overshoot": a.overshoot, "hops": hops, "seed": a.seed,
               "splits": {}}
    for split, per_hop in counts.items():
        path = out / f"{split}.jsonl"
        n = 0
        with path.open("w", encoding="utf-8") as f:
            for hop in hops:
                for i in range(per_hop):
                    seed = a.seed + split_offsets[split] + hop * 10_000 + i
                    item = make_item(seed, split, i, hop, a.facts,
                                     a.candidates, a.overshoot)
                    validate_item(item)
                    f.write(json.dumps(item, ensure_ascii=False) + "\n")
                    n += 1
        summary["splits"][split] = {"path": str(path), "items": n}
    (out / "manifest.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
