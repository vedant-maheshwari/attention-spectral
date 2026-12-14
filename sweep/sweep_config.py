"""Everything the sweep fixes in advance (SWEEP_PLAN.md): models, depths, gammas,
rotation draws, seeds, question sets and conditions. Pure Python, no torch, so the
runner, the analysis and the checks all read the same definitions."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA = HERE / "data"                      # made by make_test_set.py
PILOT_BENCH = ROOT / "benchmark_v4" / "data"
RUNS = HERE / "runs"

# ------------------------------------------------------------------ models
# edit: the module whose output is the attention block's contribution to the residual
#   stream. "o_proj" for pre-norm models (Llama, Qwen, Mistral). Gemma 2 and OLMo 2 put
#   a norm on the attention output before adding it ("post_attention_layernorm" in
#   their HF code), so the edit goes after that norm; editing o_proj there would be
#   partly undone by the norm. (In Llama/Qwen/Mistral, post_attention_layernorm is the
#   norm before the MLP: never edit it there.)
MODELS = {
    "llama3_8b":   {"hf": "meta-llama/Meta-Llama-3-8B-Instruct", "layers": 32, "edit": "o_proj",
                    "attn": "sdpa", "gpu": "A100", "speed": 1.0, "gated": True},
    "qwen25_7b":   {"hf": "Qwen/Qwen2.5-7B-Instruct", "layers": 28, "edit": "o_proj",
                    "attn": "sdpa", "gpu": "A100", "speed": 1.0, "gated": False},
    "mistral_7b":  {"hf": "mistralai/Mistral-7B-Instruct-v0.3", "layers": 32, "edit": "o_proj",
                    "attn": "sdpa", "gpu": "A100", "speed": 1.0, "gated": True},
    "gemma2_9b":   {"hf": "google/gemma-2-9b-it", "layers": 42,
                    "edit": "post_attention_layernorm",
                    "attn": "eager",            # logit soft-capping needs eager attention
                    "gpu": "A100", "speed": 1.3, "gated": True},
    # alternates
    "olmo2_7b":    {"hf": "allenai/OLMo-2-1124-7B-Instruct", "layers": 32,
                    "edit": "post_attention_layernorm", "attn": "sdpa", "gpu": "A100",
                    "speed": 1.0, "gated": False},
    "qwen25_14b":  {"hf": "Qwen/Qwen2.5-14B-Instruct", "layers": 48, "edit": "o_proj",
                    "attn": "sdpa", "gpu": "A100-80GB", "speed": 2.0, "gated": False},
    "llama32_3b":  {"hf": "meta-llama/Llama-3.2-3B-Instruct", "layers": 28, "edit": "o_proj",
                    "attn": "sdpa", "gpu": "A100", "speed": 0.6, "gated": True},
}
MAIN_MODELS = ["llama3_8b", "qwen25_7b", "mistral_7b", "gemma2_9b"]
SCREEN_MODELS = list(MODELS)

# screening rules (fixed before screening; SWEEP_PLAN.md section 3.1)
SCREEN_ACC = (0.35, 0.85)                 # normal model, hops right, hops 2-5
SCREEN_PARSE = 0.90                       # share of answers with Step lines and Answer:
SCREEN_PER_HOP, SCREEN_REP_PER_HOP = 100, 25

# ------------------------------------------------------------------ design
PRIMARY_DEPTH = 0.44
OTHER_DEPTHS = [0.25, 0.62, 0.80]
DRAWS = {"a": {0.5: 4, 1.5: 4, 2.0: 8, 3.0: 4},      # gamma -> rotation draws
         "b": {0.5: 4, 2.0: 4}}
HOP1_R_DRAWS = 4
MAIN_HOPS, CONTROL_HOPS = [2, 3, 4, 5], [1]
N_TEST_PER_HOP = 160
N_CAL_PER_HOP = 8                         # calibration split, hops 1-7 -> 56 questions
MAX_NEW = 300
WIN = 12


def layer_of(n_layers: int, depth: float) -> int:
    """Depth fraction -> layer index (Python round, as in the plan's table)."""
    return int(round(depth * n_layers))


def layers_for(model: str, tier: str) -> list[int]:
    n = MODELS[model]["layers"]
    depths = [PRIMARY_DEPTH] if tier == "a" else OTHER_DEPTHS
    return [layer_of(n, d) for d in depths]


def gname(g: float) -> str:
    return f"{g:g}"


def s_name(g: float) -> str:
    return f"S{gname(g)}"


def r_name(g: float, d: int) -> str:
    return f"R{gname(g)}_d{d}"


def rot_seed(model: str, layer: int, gamma: float, draw: int) -> int:
    """Seed of rotation draw `draw` for (model, layer, gamma). Fixed in the plan."""
    key = f"{model}|{layer}|{gname(gamma)}|{draw}".encode()
    return int(hashlib.sha256(key).hexdigest()[:8], 16)


def conditions(tier: str, qset: str) -> list[str]:
    """Conditions run on each question of a set, for one (model, layer) group."""
    if tier == "screen":
        return ["B"] if qset == "main" else ["B", "B_rep"]
    if tier == "a" and qset == "hop1":
        return ["B", s_name(2.0)] + [r_name(2.0, d) for d in range(HOP1_R_DRAWS)]
    if qset != "main":
        raise ValueError(f"no question set {qset!r} in tier {tier!r}")
    out = ["B"] if tier == "a" else []    # the normal model does not depend on the layer
    for g, n in DRAWS[tier].items():
        out += [s_name(g)] + [r_name(g, d) for d in range(n)]
    return out


def group_dir(model: str, layer) -> str:
    return f"{model}/screen" if layer is None else f"{model}/L{layer:02d}"


# ------------------------------------------------------------------ questions
def load_jsonl(p: Path) -> list[dict]:
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()]


def by_hop(items: list[dict]) -> dict[int, list[dict]]:
    out: dict[int, list[dict]] = {}
    for it in items:
        out.setdefault(it["hop"], []).append(it)
    return out


def question_sets(tier: str) -> dict[str, list[dict]]:
    """qset -> items. Screening uses the pilot split (its normal-model answers only);
    tiers a and b use the fresh test split and never the pilot questions."""
    if tier == "screen":
        h = by_hop(load_jsonl(PILOT_BENCH / "pilot.jsonl"))
        main = [it for k in MAIN_HOPS for it in h[k][:SCREEN_PER_HOP]]
        rep = {it["id"] for k in MAIN_HOPS for it in h[k][:SCREEN_REP_PER_HOP]}
        return {"main": [it for it in main if it["id"] not in rep],
                "rep": [it for it in main if it["id"] in rep]}
    h = by_hop(load_jsonl(DATA / "test.jsonl"))
    for k in MAIN_HOPS + CONTROL_HOPS:
        if len(h.get(k, [])) < N_TEST_PER_HOP:
            raise SystemExit(f"test.jsonl has {len(h.get(k, []))} hop-{k} questions; "
                             f"run make_test_set.py first")
    sets = {"main": [it for k in MAIN_HOPS for it in h[k][:N_TEST_PER_HOP]]}
    if tier == "a":
        sets["hop1"] = [it for k in CONTROL_HOPS for it in h[k][:N_TEST_PER_HOP]]
    return sets


def calibration_items() -> list[dict]:
    h = by_hop(load_jsonl(PILOT_BENCH / "calibration.jsonl"))
    return [it for k in sorted(h) for it in h[k][:N_CAL_PER_HOP]]


# ------------------------------------------------------------------ freezing
FROZEN_FILES = ["sweep/SWEEP_PLAN.md", "sweep/sweep_config.py", "sweep/modal_sweep.py",
                "sweep/sweep_analysis.py", "pilot/modal_cot_experiment.py",
                "pilot/spectral_metrics.py", "sweep/data/test.jsonl"]
FREEZE = HERE / "FREEZE.json"


def file_hashes() -> dict[str, str]:
    out = {}
    for rel in FROZEN_FILES:
        p = ROOT / rel
        out[rel] = hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else "MISSING"
    return out


def freeze_problems() -> list[str]:
    """Empty if FREEZE.json exists and every frozen file still has its hash."""
    if not FREEZE.exists():
        return ["FREEZE.json does not exist (run: python freeze.py)"]
    want = json.loads(FREEZE.read_text())["sha256"]
    now = file_hashes()
    return [f"{k} changed since freezing" for k in FROZEN_FILES if want.get(k) != now[k]]
