#!/usr/bin/env python3
"""Screen candidate Llama attention-output intervention layers.

This is a *site-selection pilot*, not the confirmatory analysis. It fits a
fixed calibration-set spectral map for each candidate layer, rescales the map
to a common median perturbation relative to that layer's residual-stream input,
then evaluates a separate pilot split. It acts on self_attn.o_proj output
immediately before residual addition; it does NOT edit post-softmax weights.

Requires: torch, transformers, numpy. Example:
  python screen_intervention_site.py \
    --model meta-llama/Llama-3.1-8B-Instruct \
    --calibration controlled_benchmark/calibration.jsonl \
    --pilot controlled_benchmark/pilot.jsonl \
    --out site_screen.json --layers all

Layer indices are zero-based. Freeze the chosen site before evaluating test.jsonl.
"""
from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def read_jsonl(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def stratified_cap(items: list[dict], cap_per_hop: int) -> list[dict]:
    groups = defaultdict(list)
    for item in items:
        groups[item["hop"]].append(item)
    return [x for h in sorted(groups) for x in groups[h][:cap_per_hop]]


def parse_layers(spec: str, n_layers: int) -> list[int]:
    if spec.strip().lower() == "all":
        return list(range(n_layers))
    out = set()
    for part in spec.split(","):
        part = part.strip()
        if "-" in part:
            lo, hi = (int(x) for x in part.split("-", 1))
            out.update(range(lo, hi + 1))
        else:
            out.add(int(part))
    result = sorted(out)
    if not result or result[0] < 0 or result[-1] >= n_layers:
        raise ValueError(f"Layer indices must be in [0, {n_layers - 1}]")
    return result


def model_layers(model):
    candidates = [
        getattr(getattr(model, "model", None), "layers", None),
        getattr(getattr(getattr(model, "base_model", None), "model", None), "layers", None),
    ]
    for value in candidates:
        if value is not None:
            return value
    raise RuntimeError("Could not locate decoder layers; expected model.model.layers")


def format_prompt(tokenizer, text: str) -> str:
    if getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": text}],
            tokenize=False, add_generation_prompt=True,
        )
    return text


def input_ids(tokenizer, item, device):
    enc = tokenizer(format_prompt(tokenizer, item["prompt"]), return_tensors="pt")
    return {k: v.to(device) for k, v in enc.items()}


def collect_layer_calibration(model, tokenizer, items, layer, device):
    """Collect o_proj outputs and corresponding block-input residual vectors."""
    outputs, residuals = [], []
    layer_module = layer
    current = {"resid": None}

    def pre_hook(_module, args):
        current["resid"] = args[0].detach()

    def out_hook(_module, _args, output):
        if not torch.is_tensor(output):
            raise TypeError("Expected self_attn.o_proj to return a tensor")
        outputs.append(output.detach()[0].float().cpu())
        residuals.append(current["resid"].detach()[0].float().cpu())
        return output

    h1 = layer_module.register_forward_pre_hook(pre_hook)
    h2 = layer_module.self_attn.o_proj.register_forward_hook(out_hook)
    try:
        with torch.inference_mode():
            for item in items:
                model(**input_ids(tokenizer, item, device), use_cache=False)
    finally:
        h1.remove()
        h2.remove()
    return outputs, residuals


def fit_operator(outputs, gamma: float, energy: float, sigma_floor: float,
                 target_delta: float, residuals):
    rows = torch.cat([x for x in outputs if x.numel()], dim=0).float()
    mu = rows.mean(0)
    centered = rows - mu
    # Thin SVD is materially cheaper than diagonalizing a 4096 x 4096 covariance.
    _u, singular, vh = torch.linalg.svd(centered, full_matrices=False)
    power = singular.square()
    cumulative = torch.cumsum(power, dim=0) / power.sum().clamp_min(1e-20)
    rank = int(torch.searchsorted(cumulative, torch.tensor(energy)).item()) + 1
    rank = min(rank, int((singular >= singular[0] * sigma_floor).sum().item()))
    rank = max(rank, 1)
    s = singular[:rank]
    basis = vh[:rank].T.contiguous()
    # c makes sum((c*sigma**gamma)^2) equal sum(sigma^2) on calibration rows.
    c = torch.sqrt(s.square().sum() / s.pow(2 * gamma).sum().clamp_min(1e-20))
    raw_coeff = c * s.pow(gamma - 1) - 1.0

    def delta_for(y):
        z = (y.float() - mu) @ basis
        return (z * raw_coeff) @ basis.T

    ratios = []
    for y, residual in zip(outputs, residuals):
        d = delta_for(y)
        ratios.append((d.norm() / residual.norm().clamp_min(1e-12)).item())
    raw_median = float(np.median(ratios))
    if raw_median <= 1e-12:
        raise RuntimeError("Calibration intervention is numerically zero")
    alpha = target_delta / raw_median
    coeff = raw_coeff * alpha

    # Actual stable-rank shift on calibration rows after the common-strength scale.
    transformed = rows + ((centered @ basis) * coeff) @ basis.T
    before_s = torch.linalg.svdvals(centered)
    after_centered = transformed - transformed.mean(0)
    after_s = torch.linalg.svdvals(after_centered)

    def stable_rank(sv):
        return float(sv.square().sum() / sv[0].square().clamp_min(1e-20))

    actual_ratios = [r * alpha for r in ratios]
    return {
        "mu": mu, "basis": basis, "coeff": coeff,
        "rank": rank, "alpha": alpha,
        "delta_ratio_median": float(np.median(actual_ratios)),
        "stable_rank_before": stable_rank(before_s),
        "stable_rank_after": stable_rank(after_s),
    }


def install_operator(layer_module, op):
    def hook(_module, _args, output):
        mu = op["mu"].to(device=output.device, dtype=torch.float32)
        basis = op["basis"].to(device=output.device, dtype=torch.float32)
        coeff = op["coeff"].to(device=output.device, dtype=torch.float32)
        y = output.float()
        z = (y - mu) @ basis
        edited = y + (z * coeff) @ basis.T
        return edited.to(output.dtype)
    return layer_module.self_attn.o_proj.register_forward_hook(hook)


def generate_one(model, tokenizer, item, device, max_new_tokens, layer=None, op=None):
    handle = install_operator(layer, op) if layer is not None else None
    try:
        enc = input_ids(tokenizer, item, device)
        with torch.inference_mode():
            gen = model.generate(**enc, max_new_tokens=max_new_tokens,
                                 do_sample=False, use_cache=True,
                                 pad_token_id=tokenizer.eos_token_id)
        continuation = gen[0, enc["input_ids"].shape[1]:]
        text = tokenizer.decode(continuation, skip_special_tokens=True)
    finally:
        if handle is not None:
            handle.remove()
    match = re.search(r"E\d{4}", text)
    pred = match.group(0) if match else None
    return {"prediction": pred, "correct": pred == item["answer"],
            "parsed": pred is not None, "text": text}


def accuracy_by_hop(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r["hop"]].append(r["correct"])
    return {str(h): float(np.mean(v)) for h, v in sorted(groups.items())}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, help="HF model id or local checkpoint")
    p.add_argument("--calibration", required=True)
    p.add_argument("--pilot", required=True)
    p.add_argument("--out", default="site_screen.json")
    p.add_argument("--layers", default="all",
                   help="zero-based list/ranges, or 'all' (recommended for unbiased screening)")
    p.add_argument("--gamma", type=float, default=1.2)
    p.add_argument("--target-delta", type=float, default=0.01,
                   help="median ||edited-attn_output|| / ||block-input residual||")
    p.add_argument("--energy", type=float, default=0.99)
    p.add_argument("--sigma-floor", type=float, default=1e-3)
    p.add_argument("--calibration-per-hop", type=int, default=8)
    p.add_argument("--pilot-per-hop", type=int, default=20)
    p.add_argument("--max-shallow-drop", type=float, default=0.15,
                   help="maximum allowed 1-hop accuracy drop for an eligible site")
    p.add_argument("--max-new-tokens", type=int, default=8)
    p.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    p.add_argument("--trust-remote-code", action="store_true")
    a = p.parse_args()

    if a.device == "auto":
        device = "cuda" if torch.cuda.is_available() else (
            "mps" if torch.backends.mps.is_available() else "cpu")
    else:
        device = a.device
    if device == "cuda":
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    elif device == "mps":
        dtype = torch.float16
    else:
        dtype = torch.float32

    tokenizer = AutoTokenizer.from_pretrained(a.model, trust_remote_code=a.trust_remote_code)
    model = AutoModelForCausalLM.from_pretrained(
        a.model, torch_dtype=dtype, trust_remote_code=a.trust_remote_code,
    ).to(device).eval()
    layers = model_layers(model)
    site_ids = parse_layers(a.layers, len(layers))
    calibration = stratified_cap(read_jsonl(a.calibration), a.calibration_per_hop)
    pilot = stratified_cap(read_jsonl(a.pilot), a.pilot_per_hop)
    if not calibration or not pilot:
        raise ValueError("Calibration and pilot files must contain benchmark items")

    # Baseline pilot is shared across all candidate layers.
    baseline = []
    print(f"Device={device}; layers={site_ids}; calibration={len(calibration)}; pilot={len(pilot)}")
    for j, item in enumerate(pilot):
        pred = generate_one(model, tokenizer, item, device, a.max_new_tokens)
        baseline.append({"id": item["id"], "hop": item["hop"], **pred})
        if (j + 1) % 25 == 0:
            print(f"baseline pilot: {j + 1}/{len(pilot)}")

    results = []
    for layer_id in site_ids:
        print(f"Calibrating layer {layer_id} ...")
        ys, residuals = collect_layer_calibration(
            model, tokenizer, calibration, layers[layer_id], device
        )
        op = fit_operator(ys, a.gamma, a.energy, a.sigma_floor,
                          a.target_delta, residuals)
        del ys, residuals
        edited = []
        for j, item in enumerate(pilot):
            pred = generate_one(model, tokenizer, item, device, a.max_new_tokens,
                                layers[layer_id], op)
            edited.append({"id": item["id"], "hop": item["hop"], **pred})
        base_acc = accuracy_by_hop(baseline)
        edit_acc = accuracy_by_hop(edited)
        shallow_drop = base_acc.get("1", 0.0) - edit_acc.get("1", 0.0)
        sr_drop = op["stable_rank_before"] - op["stable_rank_after"]
        eligible = shallow_drop <= a.max_shallow_drop and sr_drop > 0
        # Site score is based on calibration spectral change per matched
        # residual-relative dose. Pilot accuracy is only a shallow-task safety gate.
        score = sr_drop / max(op["delta_ratio_median"], 1e-12) if eligible else None
        row = {
            "layer_zero_based": layer_id, "gamma": a.gamma,
            "calibration_rank": op["rank"], "calibration_alpha": op["alpha"],
            "target_delta_ratio": a.target_delta,
            "realized_delta_ratio_median": op["delta_ratio_median"],
            "stable_rank_before": op["stable_rank_before"],
            "stable_rank_after": op["stable_rank_after"],
            "stable_rank_drop": sr_drop,
            "baseline_accuracy_by_hop": base_acc,
            "intervention_accuracy_by_hop": edit_acc,
            "shallow_accuracy_drop": shallow_drop,
            "eligible": eligible, "selection_score": score,
        }
        results.append(row)
        print(json.dumps(row))

    eligible = [r for r in results if r["eligible"]]
    chosen = max(eligible, key=lambda r: r["selection_score"]) if eligible else None
    report = {
        "model": a.model, "device": device,
        "intervention_site": "self_attn.o_proj output, before residual addition",
        "not_intervened": "post-softmax attention probability matrix",
        "layer_indices_are_zero_based": True,
        "selection_rule": (
            "Among sites with positive calibration stable-rank reduction and "
            "1-hop pilot accuracy drop <= max_shallow_drop, select the largest "
            "stable-rank reduction per realized residual-relative perturbation."
        ),
        "chosen": chosen, "sites": results,
        "baseline_pilot_accuracy_by_hop": accuracy_by_hop(baseline),
        "settings": vars(a),
        "warning": "Pilot-selected site must be frozen before evaluating test.jsonl.",
    }
    Path(a.out).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved {a.out}")
    if chosen:
        print(f"Selected zero-based layer: {chosen['layer_zero_based']}")
    else:
        print("No site met the selection rule; adjust the pilot design, not the test set.")


if __name__ == "__main__":
    main()
