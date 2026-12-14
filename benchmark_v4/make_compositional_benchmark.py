#!/usr/bin/env python3
"""Compositional multi-hop benchmark (v4): heterogeneous relations, named people.

What changed from v3 (mentor-only chains with E#### labels):
  * Every hop uses its own relation (mentor, manager, doctor, landlord, lawyer,
    coach, teacher, accountant, dentist). The question is a nested natural
    language composition, e.g.
        "Who is the dentist of the landlord of the mentor of Mara Voss?"
    so at every step the model must pick the right relation out of several
    that leave the same person, not just follow the only arrow.
  * Facts are stated in varied paraphrases, including inverse voice
    ("Mara Voss rents a flat from Hugo Dahl" = Hugo Dahl is her landlord), so
    the relation has to be understood, not string-matched.
  * People have natural, invented names (unique first names and surnames per
    item), so nothing can come from memorised world knowledge.

Lures and controls (each candidate's role is stored in `candidate_roles`):
  answer        the correct person
  hop_minus_1   one step short on the target path
  hop_plus_1    one step too far (the path continues with the last relation
                again, so "apply the last relation once more" lands here)
  wrong_branch  right final relation, but reached through a wrong relation at
                the previous step (h>=2); at h=1 a parallel-path person
  parallel      reached by the same relation sequence (the whole
                relation path of the question) from a *different* start person;
                defeats any heuristic that matches relation patterns without
                tracking who the chain started from
  random        person whose incoming fact uses the question's last relation,
                on an unrelated chain
  * Every person on the target path also has a wrong-relation branch.
  * Every candidate is mentioned exactly 3 times in the prompt, so frequency
    is uninformative; all candidates except hop_minus_1 enter through the
    question's last relation, so "pick whoever is the <last relation> of
    someone" is near chance.
  * The fact count is fixed, and fact paraphrases are chosen so every prompt
    has the same character length (+-tol), at every hop. Only the question
    grows with depth, by one "the X of" per hop.

Usage:
  python3 make_compositional_benchmark.py --out data
"""
from __future__ import annotations

import argparse
import json
import random
import re
import statistics
from collections import Counter
from pathlib import Path

VERSION = 4

# relation -> (question noun, fact templates). {a} = the person, {b} = their <rel>.
RELATIONS: dict[str, list[str]] = {
    "mentor": ["The mentor of {a} is {b}.", "{b} mentors {a}.",
               "{a} is mentored by {b}.", "{a} has {b} as a mentor."],
    "manager": ["The manager of {a} is {b}.", "{b} manages {a}.",
                "{a} reports to {b}.", "At work, {a} reports directly to {b}."],
    "doctor": ["The doctor of {a} is {b}.", "{b} is {a}'s doctor.",
               "{a} is a patient of {b}.", "{a} goes to {b} for medical care."],
    "landlord": ["The landlord of {a} is {b}.", "{a} rents from {b}.",
                 "{b} is {a}'s landlord.", "{a} rents a flat owned by {b}."],
    "lawyer": ["The lawyer of {a} is {b}.", "{b} represents {a}.",
               "{a} is represented by {b}.", "{a} hired {b} as a lawyer."],
    "coach": ["The coach of {a} is {b}.", "{b} coaches {a}.",
              "{a} is coached by {b}.", "{a} trains under coach {b}."],
    "teacher": ["The teacher of {a} is {b}.", "{b} teaches {a}.",
                "{a} is taught by {b}.", "{a} takes lessons from {b}."],
    "accountant": ["The accountant of {a} is {b}.", "{b} does {a}'s taxes.",
                   "{a}'s accountant is {b}.", "{a} pays {b} to handle the accounts."],
    "dentist": ["The dentist of {a} is {b}.", "{b} is {a}'s dentist.",
                "{a} sees {b} for dental care.", "{a}'s teeth are looked after by {b}."],
}
RELS = list(RELATIONS)

FIRST = """Abel Agnes Anouk Arjun Bram Boris Bianca Bodil Cato Clara Cyrus Calla
Dara Dmitri Dorian Delia Elio Edith Elsa Emil Faye Felix Farah Freya Gwen Greta
Gideon Gustav Hugo Hana Hedda Helga Ines Igor Ivo Isak Joel Jonas Juno Jasper
Kira Kasper Kofi Liam Lena Leon Linus Lotte Mara Milo Mateo Mika Nico Nadia Nora
Naomi Olga Oskar Otto Orla Pia Priya Petra Paulo Quin Rhea Rosa Rafael Ronja
Sven Silas Sana Selma Tova Theo Tobias Tarek Umar Ulla Ursula Vera Viktor
Valeria Vidar Wren Wanda Willem Wendel Xavi Yara Yusuf Yvette Zane Zelda Zora""".split()
LAST = """Voss Halden Brask Corvin Dahl Eskel Falk Grell Hollis Ingram Jarvik Kessler
Lund Marlow Nyberg Ostrand Pell Quist Rourke Sandor Thorne Ulvik Varga Wexley
Yates Zeller Ashby Brecht Calder Drummond Ellery Fenwick Garrow Hask Ivers
Jessop Kerrigan Lisle Mordaunt Nash Orme Pryor Rask Stroud Tallis Vane Aldous
Birk Crane Dorsey Elmstead Gale Harrow Kemp Lowry Merrin Novak Pascoe Rennick
Sallow Tarrant Whitlow Yorke Ambler Bexley Coyle Dunmore Everard Frisk""".split()
assert len({f[:3] for f in FIRST}) == len(FIRST), "first names need unique 3-letter prefixes"
assert len(set(LAST)) == len(LAST) and not set(FIRST) & set(LAST)

N_PARALLEL = 2
PARALLEL_MAX = 99  # parallel paths copy the whole relation path
HEADER = "Facts:\n"


class Graph:
    def __init__(self, rng: random.Random):
        self.rng, self.n, self.edges, self.out = rng, 0, [], {}

    def new(self) -> int:
        self.n += 1
        self.out[self.n - 1] = {}
        return self.n - 1

    def add(self, a: int, rel: str, b: int) -> None:
        assert rel not in self.out[a], "relations are functional"
        self.out[a][rel] = b
        self.edges.append((a, rel, b))

    def free_rel(self, a: int, exclude=()) -> str:
        opts = [r for r in RELS if r not in self.out[a] and r not in exclude]
        return self.rng.choice(opts)

    def path(self, root: int, rels) -> list[int]:
        nodes = [root]
        for r in rels:
            b = self.new()
            self.add(nodes[-1], r, b)
            nodes.append(b)
        return nodes


def min_facts(hop: int, n_candidates: int, overshoot: int) -> int:
    k = min(hop, PARALLEL_MAX)
    n_random = n_candidates - 4 - N_PARALLEL
    return ((hop + overshoot) + hop + 2 + 3
            + N_PARALLEL * (k + 2) + n_random * 4)


def question_text(rels: list[str], start: str, style: str) -> str:
    if style == "nested":
        inner = start
        for r in rels:
            inner = f"the {r} of {inner}"
        q = "Who is " + inner + "?"
    else:  # possessive
        q = "Who is " + start + "'s " + "'s ".join(rels) + "?"
    return q


def build_prompt(lines: list[str], question: str) -> str:
    return (HEADER + "\n".join(lines) + "\n\nQuestion: " + question
            + " Reply with only the person's full name.\nAnswer:")


def make_item(seed: int, split: str, item_id: int, hop: int, facts_count: int,
              n_candidates: int, overshoot: int, target_chars: int | None,
              tol: int = 15) -> dict:
    rng = random.Random(seed)
    if overshoot < 2:
        raise ValueError("overshoot must be >= 2")
    n_random = n_candidates - 4 - N_PARALLEL
    if n_random < 0:
        raise ValueError(f"candidates must be >= {4 + N_PARALLEL}")
    if facts_count < min_facts(hop, n_candidates, overshoot):
        raise ValueError(f"facts must be >= {min_facts(hop, n_candidates, overshoot)} "
                         f"at hop {hop}")
    g = Graph(rng)

    # Target path: no immediate relation repeats inside the question; the first
    # overshoot step repeats the last question relation (hop_plus_1 lure).
    rels = []
    for _ in range(hop):
        rels.append(rng.choice([r for r in RELS if not rels or r != rels[-1]]))
    over = [rels[-1]]
    for _ in range(overshoot - 1):
        over.append(rng.choice([r for r in RELS if r != over[-1]]))
    chain = g.path(g.new(), rels + over)
    answer = chain[hop]

    # Wrong-relation branch from every node on the question path.
    branch = [None] * hop
    for i in range(hop):
        branch[i] = g.new()
        g.add(chain[i], g.free_rel(chain[i]), branch[i])

    roles = {answer: "answer", chain[hop - 1]: "hop_minus_1", chain[hop + 1]: "hop_plus_1"}

    # wrong_branch: last relation applied to the branch off chain[hop-2].
    if hop >= 2:
        wb = g.new()
        g.add(branch[hop - 2], rels[-1], wb)
        roles[wb] = "wrong_branch"
    else:
        wb = g.path(g.new(), rels)[-1]
        roles[wb] = "parallel"
    g.add(wb, g.free_rel(wb), g.new())
    g.add(wb, g.free_rel(wb), g.new())

    # Parallel paths: same last k relations from a fresh root.
    k = min(hop, PARALLEL_MAX)
    for _ in range(N_PARALLEL):
        nodes = g.path(g.new(), rels[-k:])
        roles[nodes[-1]] = "parallel"
        g.add(nodes[-1], g.free_rel(nodes[-1]), g.new())
        g.add(nodes[-1], g.free_rel(nodes[-1]), g.new())

    # Random chains whose candidate node enters via the last relation.
    random_spines = []
    for _ in range(n_random):
        r_in = rels[-1]
        r_first = rng.choice([r for r in RELS if r != r_in])
        nodes = g.path(g.new(), [r_first, r_in])
        roles[nodes[-1]] = "random"
        g.add(nodes[-1], g.free_rel(nodes[-1]), g.new())
        g.add(nodes[-1], g.free_rel(nodes[-1]), g.new())
        random_spines.append(nodes)

    # Every candidate is mentioned 3 times: one incoming fact plus two outgoing.
    for c in (answer, chain[hop + 1]):
        g.add(c, g.free_rel(c), g.new())
    candidates = set(roles)

    # Filler: extend non-candidate structure until the fact budget is used.
    while len(g.edges) < facts_count:
        eligible = [n for n in g.out if n not in candidates and n != chain[0]
                    and len(g.out[n]) < 3]
        a = rng.choice(eligible)
        g.add(a, g.free_rel(a), g.new())

    # Names: unique first names and surnames within the item.
    firsts = rng.sample(FIRST, g.n)
    lasts = rng.sample(LAST, g.n)
    name = [f"{f} {l}" for f, l in zip(firsts, lasts)]

    edges = g.edges[:]
    rng.shuffle(edges)
    facts = [{"a": name[a], "rel": r, "b": name[b], "t": rng.randrange(len(RELATIONS[r]))}
             for a, r, b in edges]
    style = "nested" if item_id % 2 == 0 else "possessive"
    question = question_text(rels, name[chain[0]], style)

    def render(f):
        return RELATIONS[f["rel"]][f["t"]].format(a=f["a"], b=f["b"])

    def length():
        return len(build_prompt([render(f) for f in facts], question))

    if target_chars is not None:
        for _ in range(20):
            diff = target_chars - length()
            if abs(diff) <= tol:
                break
            for f in rng.sample(facts, len(facts)):
                cur = len(render(f))
                best = min(range(len(RELATIONS[f["rel"]])),
                           key=lambda t: abs(diff - (len(RELATIONS[f["rel"]][t].format(
                               a=f["a"], b=f["b"])) - cur)))
                new_len = len(RELATIONS[f["rel"]][best].format(a=f["a"], b=f["b"]))
                if abs(diff - (new_len - cur)) < abs(diff):
                    diff -= new_len - cur
                    f["t"] = best
                if abs(diff) <= tol:
                    break
        if abs(target_chars - length()) > tol:
            raise RuntimeError("could not length-match")

    prompt = build_prompt([render(f) for f in facts], question)
    cand = [name[c] for c in roles]
    rng.shuffle(cand)
    role_by_name = {name[c]: roles[c] for c in roles}
    return {
        "id": f"{split}-h{hop}-{item_id:05d}", "split": split, "seed": seed,
        "version": VERSION, "hop": hop, "prompt": prompt, "question": question,
        "question_style": style, "answer": name[answer],
        "candidates": cand, "candidate_roles": {c: role_by_name[c] for c in cand},
        "candidate_offsets": {c: {"answer": 0, "hop_minus_1": -1, "hop_plus_1": 1}
                              .get(role_by_name[c]) for c in cand},
        "relation_path": rels, "overshoot_relations": over,
        "target_start": name[chain[0]], "target_chain": [name[n] for n in chain],
        "facts": facts, "facts_count": facts_count, "candidate_count": n_candidates,
        "overshoot": overshoot, "prompt_chars": len(prompt),
    }


def validate_item(item: dict, target_chars: int | None, tol: int = 15) -> None:
    facts = item["facts"]
    lines = [RELATIONS[f["rel"]][f["t"]].format(a=f["a"], b=f["b"]) for f in facts]
    assert item["prompt"] == build_prompt(lines, item["question"]), "prompt != facts"
    assert len(facts) == item["facts_count"]
    graph = {}
    for f in facts:
        key = (f["a"], f["rel"])
        assert key not in graph, f"{item['id']}: {key} has two values"
        graph[key] = f["b"]
    people = {f["a"] for f in facts} | {f["b"] for f in facts}
    firsts = [p.split()[0] for p in people]
    lasts = [p.split()[1] for p in people]
    assert len(set(firsts)) == len(firsts) and len(set(lasts)) == len(lasts)

    hop, rels = item["hop"], item["relation_path"]
    walk = [item["target_start"]]
    for r in rels + item["overshoot_relations"]:
        walk.append(graph[(walk[-1], r)])
    assert walk == item["target_chain"]
    assert walk[hop] == item["answer"]
    # The question's relations, in order, recovered from the question text.
    q = item["question"]
    if item["question_style"] == "nested":
        found = re.findall(r"the (\w+) of", q)[::-1]
    else:
        found = re.findall(r"'s (\w+)", q)
    assert found == rels, (found, rels)

    cands = item["candidates"]
    assert len(cands) == len(set(cands)) == item["candidate_count"]
    incoming = {f["b"]: f["rel"] for f in facts}
    for c, role in item["candidate_roles"].items():
        n = len(re.findall(rf"\b{re.escape(c)}\b", item["prompt"]))
        assert n == 3, f"{item['id']}: {c} ({role}) occurs {n} times"
        if role == "answer":
            assert c == walk[hop]
        elif role == "hop_minus_1":
            assert c == walk[hop - 1]
        elif role == "hop_plus_1":
            assert c == walk[hop + 1] and incoming[c] == rels[-1]
        else:
            assert c not in walk and incoming[c] == rels[-1], (role, c)
    if target_chars is not None:
        assert abs(item["prompt_chars"] - target_chars) <= tol


def shortcut_audit(items: list[dict]) -> dict:
    """Accuracy of label-free heuristics; each should be near 1/K."""
    out = Counter()
    for it in items:
        facts = it["facts"]
        incoming = {f["b"]: f["rel"] for f in facts}
        parent = {f["b"]: f["a"] for f in facts}
        last = it["relation_path"][-1]
        cands = it["candidates"]
        # (a) any candidate entering through the question's last relation
        pool = [c for c in cands if incoming.get(c) == last]
        out["last_relation"] += (it["answer"] in pool) / max(len(pool), 1)
        # (b) longest matching relation suffix, ignoring who the chain starts from
        def suffix_len(c):
            n, x = 0, c
            for r in reversed(it["relation_path"]):
                if incoming.get(x) != r:
                    break
                n, x = n + 1, parent[x]
            return n
        best = max(suffix_len(c) for c in cands)
        pool = [c for c in cands if suffix_len(c) == best]
        out["relation_suffix"] += (it["answer"] in pool) / len(pool)
        # (c) candidate mentioned earliest in the facts
        first = min(cands, key=lambda c: it["prompt"].index(c))
        out["first_mentioned"] += first == it["answer"]
        out["n"] += 1
    n = out.pop("n")
    return {k: round(v / n, 3) for k, v in out.items()} | {"chance": round(1 / items[0]["candidate_count"], 3)}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="data")
    p.add_argument("--hops", default="1,2,3,4,5,6,7")
    p.add_argument("--facts", type=int, default=48)
    p.add_argument("--candidates", type=int, default=8)
    p.add_argument("--overshoot", type=int, default=2)
    p.add_argument("--tol", type=int, default=15, help="prompt length tolerance (chars)")
    p.add_argument("--calibration-per-hop", type=int, default=64)
    p.add_argument("--pilot-per-hop", type=int, default=200)
    p.add_argument("--test-per-hop", type=int, default=0)
    p.add_argument("--seed", type=int, default=20261129)
    a = p.parse_args()
    hops = [int(x) for x in a.hops.split(",")]
    need = max(min_facts(h, a.candidates, a.overshoot) for h in hops)
    if a.facts < need:
        p.error(f"--facts must be >= {need} for these hops")

    # One fixed target length per configuration: median natural length.
    probe = [make_item(a.seed + 9_000_000 + 1000 * h + i, "probe", i, h, a.facts,
                       a.candidates, a.overshoot, None)["prompt_chars"]
             for h in hops for i in range(30)]
    target = int(statistics.median(probe))

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    counts = {"calibration": a.calibration_per_hop, "pilot": a.pilot_per_hop,
              "test": a.test_per_hop}
    offsets = {"calibration": 0, "pilot": 1_000_000, "test": 2_000_000}
    summary = {"version": VERSION, "facts": a.facts, "candidate_count": a.candidates,
               "overshoot": a.overshoot, "hops": hops, "seed": a.seed,
               "target_chars": target, "tol": a.tol, "relations": RELS, "splits": {}}
    for split, per_hop in counts.items():
        path = out / f"{split}.jsonl"
        items = []
        for hop in hops:
            for i in range(per_hop):
                base = a.seed + offsets[split] + hop * 10_000 + i
                for attempt in range(10):
                    try:
                        item = make_item(base + attempt * 100_000_000, split, i, hop,
                                         a.facts, a.candidates, a.overshoot, target, a.tol)
                        break
                    except RuntimeError:
                        continue
                else:
                    raise RuntimeError(f"length match failed for {split} h{hop} #{i}")
                validate_item(item, target, a.tol)
                items.append(item)
        with path.open("w", encoding="utf-8") as f:
            for it in items:
                f.write(json.dumps(it, ensure_ascii=False) + "\n")
        info = {"path": str(path), "items": len(items)}
        if items:
            info["shortcut_audit"] = shortcut_audit(items)
            info["prompt_chars_by_hop"] = {
                h: [min(x["prompt_chars"] for x in items if x["hop"] == h),
                    max(x["prompt_chars"] for x in items if x["hop"] == h)]
                for h in hops}
        summary["splits"][split] = info
    (out / "manifest.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
