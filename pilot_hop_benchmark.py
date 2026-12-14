import argparse
import json
import random
import re

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

NAME_POOL = """Alice Bob Carol David Emma Frank Grace Henry Irene Jack Kate Leo Mary Nick Olivia Paul Quinn Rose Sam Tom
Uma Victor Wendy Xavier Yara Zoe Adam Ben Chris Dan Eric Fred George Hugo Ian James Kevin Luke Mark Nora Oscar Peter
Ryan Sara Tina Vera Will Amy Anna Beth Clara Diana Ella Fiona Hannah Julia Laura Lucy Maria Nina Paula Ruby Sophie""".split()


def single_token_names(tok):
    keep = []
    for n in NAME_POOL:
        if len(tok.encode(" " + n, add_special_tokens=False)) == 1 and len(tok.encode(n, add_special_tokens=False)) == 1:
            keep.append(n)
    return keep


def make_item(rng, names, h, n_facts, k_cands, ordered=False):
    lengths = [h] * (n_facts // h)
    if n_facts % h:
        lengths.append(n_facts % h)
    need = sum(L + 1 for L in lengths)
    if need > len(names):
        raise ValueError(f"need {need} names, have {len(names)}; lower n_facts or raise pool")
    ents = rng.sample(names, need)
    chains, i = [], 0
    for L in lengths:
        chains.append(ents[i:i + L + 1])
        i += L + 1
    target = chains[0]
    if ordered:
        order = chains[:]
        rng.shuffle(order)
        facts = [f"The mentor of {c[j]} is {c[j + 1]}." for c in order for j in range(len(c) - 1)]
    else:
        facts = [f"The mentor of {c[j]} is {c[j + 1]}." for c in chains for j in range(len(c) - 1)]
        rng.shuffle(facts)
    answer = target[-1]
    wrong_hops = target[1:-1]
    distractor_ends = [c[-1] for c in chains[1:]]
    rng.shuffle(distractor_ends)
    cands = [answer] + wrong_hops + distractor_ends
    cands = cands[:max(k_cands, len(wrong_hops) + 1)]
    rng.shuffle(cands)
    query = "the mentor of " * h + target[0]
    prompt = "Facts:\n" + "\n".join(facts) + f"\n\nQuestion: Who is {query}?\nAnswer:"
    return {"h": h, "prompt": prompt, "answer": answer, "candidates": cands, "wrong_hops": wrong_hops}


def build(seed, hops, n_items, n_facts, k_cands, names, ordered=False):
    rng = random.Random(seed)
    return [make_item(rng, names, h, n_facts, k_cands, ordered) for h in hops for _ in range(n_items)]


COT_SUFFIX = "\n\nThink step by step, following one link at a time. End with a line of the form 'Final answer: <name>'."


def parse_cot(text, cands):
    m = re.findall(r"Final answer:\s*([A-Za-z]+)", text)
    if m and m[-1] in cands:
        return m[-1]
    hits = [(text.rfind(c), c) for c in cands if c in text]
    return max(hits)[1] if hits else None


@torch.no_grad()
def score_cot(model, tok, items, device, max_new_tokens):
    out = []
    for it in items:
        q = it["prompt"].rsplit("\nAnswer:", 1)[0] + COT_SUFFIX
        text = tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True)
        ids = tok(text, return_tensors="pt").to(device)
        gen = model.generate(**ids, max_new_tokens=max_new_tokens, do_sample=False)
        resp = tok.decode(gen[0, ids["input_ids"].shape[1]:], skip_special_tokens=True)
        pred = parse_cot(resp, it["candidates"])
        out.append({"h": it["h"], "n_tokens": ids["input_ids"].shape[1], "correct": pred == it["answer"],
                    "wrong_hop": pred in it["wrong_hops"], "k": len(it["candidates"]),
                    "unparsed": pred is None, "response": resp})
    return out


@torch.no_grad()
def score(model, tok, items, use_chat, device):
    out = []
    for it in items:
        text = it["prompt"]
        if use_chat:
            text = tok.apply_chat_template([{"role": "user", "content": it["prompt"]}], tokenize=False, add_generation_prompt=True)
        ids = tok(text, return_tensors="pt").to(device)
        logits = model(**ids).logits[0, -1].float()
        prefix = "" if use_chat else " "
        cand_ids = [tok.encode(prefix + c, add_special_tokens=False)[0] for c in it["candidates"]]
        pred = it["candidates"][int(torch.argmax(logits[cand_ids]))]
        out.append({"h": it["h"], "n_tokens": ids["input_ids"].shape[1], "correct": pred == it["answer"],
                    "wrong_hop": pred in it["wrong_hops"], "k": len(it["candidates"])})
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    p.add_argument("--hops", default="1,2,3,4,5,6,7")
    p.add_argument("--n_items", type=int, default=200)
    p.add_argument("--n_facts", type=int, default=12)
    p.add_argument("--k_cands", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--chat", action="store_true")
    p.add_argument("--ordered", action="store_true")
    p.add_argument("--cot", action="store_true")
    p.add_argument("--max_new_tokens", type=int, default=256)
    p.add_argument("--out", default="pilot_results.json")
    a = p.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" and torch.cuda.is_bf16_supported() else torch.float32
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=dtype).to(device).eval()
    names = single_token_names(tok)
    hops = [int(x) for x in a.hops.split(",")]
    items = build(a.seed, hops, a.n_items, a.n_facts, a.k_cands, names, a.ordered)
    res = score_cot(model, tok, items, device, a.max_new_tokens) if a.cot else score(model, tok, items, a.chat, device)
    print(f"single-token names available: {len(names)}")
    print(f"{'h':>2} {'acc':>6} {'wrong_hop':>9} {'chance':>7} {'wh_chance':>9} {'unparsed':>8} {'tokens':>7}")
    for h in hops:
        r = [x for x in res if x["h"] == h]
        acc = sum(x["correct"] for x in r) / len(r)
        wh = sum(x["wrong_hop"] for x in r) / len(r)
        ch = sum(1 / x["k"] for x in r) / len(r)
        whc = sum((h - 1) / x["k"] for x in r) / len(r)
        up = sum(x.get("unparsed", False) for x in r) / len(r)
        nt = sum(x["n_tokens"] for x in r) / len(r)
        print(f"{h:>2} {acc:6.3f} {wh:9.3f} {ch:7.3f} {whc:9.3f} {up:8.3f} {nt:7.1f}")
    json.dump({"args": vars(a), "results": res}, open(a.out, "w"))


if __name__ == "__main__":
    main()
