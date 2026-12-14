"""E0 pilot on Modal (A100): Llama-3.1-8B-Instruct on the controlled hop benchmark.

Runs from the CAMEO venv (it has Modal installed and is already logged in):

  cd ~/Desktop/attention/pilot
  source ~/Desktop/cameo/cameo/bin/activate
  MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run modal_pilot.py --per-hop 3 --layers 14 --r-draws 1 --n-shards 1 --n-sim 20   # smoke test
  MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run modal_pilot.py                                                                 # full pilot

(MODAL_IMAGE_BUILDER_VERSION is needed because CAMEO's Modal client is older than
the workspace's image builder.)

Pipeline (all in one `modal run`):
  1. make_benchmark   (CPU)   regenerate the v3 benchmark in the container:
                              calibration 64/hop, pilot 200/hop, test 0 (never touched)
  2. baseline_shard   (A100 x n_shards, parallel)   accuracy + spectral + sink artefacts
     intervene_layer  (A100 x len(layers), parallel) S vs R contrast + unit tests per layer
  3. analyze          (CPU)   tables, figures, power simulation, REPORT.md
  4. the whole run directory is downloaded to ./runs/<run_id>/

Everything is also kept on the Modal volume "attention-pilot" under /<run_id>/:
  ~/Desktop/cameo/cameo/bin/modal volume get attention-pilot <run_id> ./runs/

Baseline-equating sweep only (facts x K, direct + free-generation accuracy):
  MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run modal_pilot.py --sweep

Re-analyse an existing run without GPUs:
  ~/Desktop/cameo/cameo/bin/modal run modal_pilot.py --run-id <run_id> --skip-baseline --skip-interventions
"""
from __future__ import annotations

import io
import tarfile
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
GENERATOR = HERE.parent / "25 nov results" / "new dataset result" / "make_controlled_hop_benchmark.py"
REMOTE = "/root/pilot"
RESULTS = "/results"
GPU = "A100"

app = modal.App("attention-pilot")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch",
        "transformers==5.12.1",      # same pin as CAMEO's Modal scripts
        "accelerate",
        "numpy",
        "pandas",
        "pyarrow",
        "scipy",
        "statsmodels",
        "matplotlib",
    )
    .env({"PYTHONUNBUFFERED": "1", "TOKENIZERS_PARALLELISM": "false",
          "TRITON_DEFAULT_FP_FUSION": "1"})
    .add_local_file(str(GENERATOR), f"{REMOTE}/make_controlled_hop_benchmark.py")
    .add_local_file(str(HERE / "pilot_experiment.py"), f"{REMOTE}/pilot_experiment.py")
    .add_local_file(str(HERE / "analyze_pilot.py"), f"{REMOTE}/analyze_pilot.py")
    .add_local_file(str(HERE / "analyze_sweep.py"), f"{REMOTE}/analyze_sweep.py")
)

volume = modal.Volume.from_name("attention-pilot", create_if_missing=True)
hf_cache = modal.Volume.from_name("huggingface_cache", create_if_missing=True)  # shared with CAMEO
hf_secret = modal.Secret.from_name("huggingface-secret")                         # Llama is gated

GPU_KW = dict(image=image, gpu=GPU, timeout=4 * 60 * 60, secrets=[hf_secret],
              volumes={RESULTS: volume, "/root/.cache/huggingface": hf_cache})


def _pe():
    import sys
    sys.path.insert(0, REMOTE)
    import pilot_experiment
    return pilot_experiment


@app.function(image=image, volumes={RESULTS: volume}, timeout=30 * 60)
def make_benchmark(run_id: str, pilot_per_hop: int = 200) -> dict:
    import json
    import subprocess
    import sys
    out = f"{RESULTS}/{run_id}/benchmark"
    subprocess.run([sys.executable, f"{REMOTE}/make_controlled_hop_benchmark.py",
                    "--out", out, "--pilot-per-hop", str(pilot_per_hop),
                    "--test-per-hop", "0"], check=True)
    volume.commit()
    return json.loads(Path(out, "manifest.json").read_text())


@app.function(**GPU_KW)
def baseline_shard(run_id: str, shard: int, n_shards: int, per_hop: int,
                   gen_tokens: int) -> dict:
    volume.reload()
    pe = _pe()
    try:
        return pe.run_baseline(f"{RESULTS}/{run_id}/benchmark", f"{RESULTS}/{run_id}",
                               shard=shard, n_shards=n_shards, per_hop=per_hop,
                               generate=gen_tokens > 0, gen_tokens=gen_tokens)
    finally:
        volume.commit()


@app.function(**GPU_KW)
def intervene_layer(run_id: str, layer: int, gammas: list[float], hops: list[int],
                    r_draws: int, per_hop: int, cal_per_hop: int) -> dict:
    volume.reload()
    pe = _pe()
    try:
        s = pe.run_intervention(f"{RESULTS}/{run_id}/benchmark", f"{RESULTS}/{run_id}",
                                layer, gammas=gammas, hops=hops, r_draws=r_draws,
                                per_hop=per_hop, cal_per_hop=cal_per_hop)
        return {"layer": layer, "unit_tests": s["unit_tests"], "timing_s": s["timing_s"]}
    finally:
        volume.commit()


@app.function(**GPU_KW)
def sweep_cell(run_id: str, facts: int, K: int, n_per_hop: int, cot_per_hop: int,
               gen_tokens: int) -> dict:
    volume.reload()
    pe = _pe()
    try:
        return pe.run_sweep_cell(f"{RESULTS}/{run_id}", facts, K, n_per_hop=n_per_hop,
                                 cot_per_hop=cot_per_hop, gen_tokens=gen_tokens,
                                 generator_dir=REMOTE)
    finally:
        volume.commit()


@app.function(image=image, volumes={RESULTS: volume}, cpu=2, memory=8192, timeout=30 * 60)
def analyze_sweep(run_id: str) -> bytes:
    import subprocess
    import sys
    volume.reload()
    run = f"{RESULTS}/{run_id}"
    subprocess.run([sys.executable, f"{REMOTE}/analyze_sweep.py", "--run", run], check=True)
    volume.commit()
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for sub in ("sweep", "sweep_analysis"):
            tar.add(f"{run}/{sub}", arcname=f"{run_id}/{sub}")
    return buf.getvalue()


def _download(blob: bytes, out_dir: str) -> Path:
    dest = Path(out_dir) if out_dir else HERE / "runs"
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(blob), mode="r:gz") as tar:
        tar.extractall(dest, filter="data")
    return dest


def _run_sweep(run_id, cells, n_per_hop, cot_per_hop, gen_tokens, out_dir):
    pe_cells = [tuple(int(v) for v in c.lower().split("x")) for c in cells.split(",") if c]
    jobs = [((f, k), sweep_cell.spawn(run_id, f, k, n_per_hop, cot_per_hop, gen_tokens))
            for f, k in pe_cells]
    print(f"launched {len(jobs)} sweep cells on {GPU}: {pe_cells}")
    for (f, k), call in jobs:
        try:
            r = call.get()
            accs = ", ".join(f"h{h}={v:.2f}" for h, v in r["direct_acc"].items())
            print(f"  ok  facts={f} K={k}: direct {accs}  ({r['seconds']:.0f}s)")
        except Exception as e:
            print(f"  FAILED facts={f} K={k}: {type(e).__name__}: {e}")
    dest = _download(analyze_sweep.remote(run_id), out_dir)
    print(f"\nsweep report: {dest / run_id / 'sweep_analysis' / 'SWEEP_REPORT.md'}")


@app.function(image=image, volumes={RESULTS: volume}, cpu=4, memory=16384,
              timeout=60 * 60)
def analyze(run_id: str, n_sim: int = 300) -> bytes:
    import subprocess
    import sys
    volume.reload()
    run = f"{RESULTS}/{run_id}"
    subprocess.run([sys.executable, f"{REMOTE}/analyze_pilot.py", "--run", run,
                    "--n-sim", str(n_sim)], check=True)
    volume.commit()
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        tar.add(run, arcname=run_id)
    return buf.getvalue()


@app.local_entrypoint()
def main(run_id: str = "", n_shards: int = 8,
         layers: str = "2,6,10,14,18,22,26,30", gammas: str = "0.5,2",
         interv_hops: str = "2", r_draws: int = 5,
         per_hop: int = 0, cal_per_hop: int = 0, pilot_per_hop: int = 200,
         gen_tokens: int = 160, skip_baseline: bool = False,
         skip_interventions: bool = False, n_sim: int = 300, out_dir: str = "",
         sweep: bool = False, cells: str = "8x4,12x4,16x4,24x4,16x8,24x8",
         sweep_per_hop: int = 100, sweep_cot_per_hop: int = 25,
         sweep_gen_tokens: int = 256):
    """--per-hop N limits pilot items per hop (0 = all 200); use it for smoke tests.
    --gen-tokens 0 skips free generation (saves ~40% of baseline time).
    --sweep runs ONLY the baseline-equating sweep over facts x K (`--cells`)."""
    run_id = run_id or time.strftime(("sweep" if sweep else "pilot") + "_%Y%m%d_%H%M%S")
    print(f"run_id = {run_id}")
    t0 = time.time()
    if sweep:
        _run_sweep(run_id, cells, sweep_per_hop, sweep_cot_per_hop, sweep_gen_tokens, out_dir)
        print(f"wall time {time.time() - t0:.0f}s")
        return

    manifest = make_benchmark.remote(run_id, pilot_per_hop)
    print(f"benchmark v{manifest.get('version')}: "
          f"{ {k: v['items'] for k, v in manifest['splits'].items()} }")

    jobs = []
    if not skip_baseline:
        for k in range(n_shards):
            jobs.append((f"baseline shard {k}",
                         baseline_shard.spawn(run_id, k, n_shards, per_hop, gen_tokens)))
    if not skip_interventions:
        g = [float(x) for x in gammas.split(",") if x]
        h = [int(x) for x in interv_hops.split(",") if x]
        for L in [int(x) for x in layers.split(",") if x]:
            jobs.append((f"intervene layer {L}",
                         intervene_layer.spawn(run_id, L, g, h, r_draws, per_hop, cal_per_hop)))
    print(f"launched {len(jobs)} GPU jobs on {GPU}")

    failed = []
    for name, call in jobs:
        try:
            res = call.get()
            if name.startswith("intervene"):
                ut = res["unit_tests"]
                print(f"  ok  {name}: identity={ut.get('gamma1_identity_pass')} "
                      f"fold={ut.get('fold_pass')}  {res['timing_s']['total']:.0f}s")
            else:
                print(f"  ok  {name}: {res['n_items']} items, "
                      f"{res['items_per_s']:.2f} items/s, "
                      f"rope check {res['rope_recompute_rel_err_max']:.1e}")
        except Exception as e:  # keep going: analyse whatever finished
            failed.append(name)
            print(f"  FAILED {name}: {type(e).__name__}: {e}")

    dest = _download(analyze.remote(run_id, n_sim), out_dir)
    print(f"\nresults: {dest / run_id}")
    print(f"report:  {dest / run_id / 'analysis' / 'REPORT.md'}")
    print(f"wall time {time.time() - t0:.0f}s")
    if failed:
        print(f"\n{len(failed)} job(s) failed: {failed}. Re-run them with --run-id {run_id} "
              f"and --skip-baseline / --layers ... as needed.")
