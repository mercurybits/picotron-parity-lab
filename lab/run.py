"""Run one picotron training configuration on CPU and collect lab metrics.

Usage:
    python lab/run.py --name dp2 --dp 2 --mbs 1 --ga 2
Every run writes results/runs/<name>/{config.json, steps.jsonl, comm_rank*.json, run.json, stdout.log}.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

LAB = Path(__file__).resolve().parents[1]
PICOTRON = LAB / "third_party" / "picotron"
PYTHON_BIN = Path(os.getenv("PICOTRON_VENV", str(Path.home() / "Developer/picotron/.venv"))) / "bin"

BASE = {
    "model": "HuggingFaceTB/SmolLM-360M-Instruct",
    "layers": 4,
    "seq_len": 128,
    "lr": 3e-4,
    "seed": 42,
    "steps": 20,
    "num_samples": 4096,
}


def build_config(a, run_dir):
    tmpl = json.loads((PICOTRON / "template" / "base_config.json").read_text())
    tmpl["distributed"].update(tp_size=a.tp, cp_size=a.cp, pp_size=a.pp, dp_size=a.dp,
                               pp_engine=a.pp_engine, backend="gloo", use_cpu=True)
    tmpl["model"].update(name=BASE["model"], num_hidden_layers=a.layers,
                         num_attention_heads=16, num_key_value_heads=4,
                         use_flash_attention=False, use_fused_adam=False)
    tmpl["training"].update(seed=BASE["seed"], learning_rate=a.lr, total_train_steps=a.steps,
                            seq_length=BASE["seq_len"], micro_batch_size=a.mbs,
                            gradient_accumulation_steps=a.ga, num_samples=BASE["num_samples"],
                            max_tokens=None)
    tmpl["dataset"].update(name="roneneldan/TinyStories", subset_name=None, num_workers=0, num_proc=1)
    tmpl["checkpoint"].update(save_dir=str(run_dir / "ckpt"), save_frequency=a.save_every or 10**9,
                              load_path=a.load or "")
    tmpl["logging"].update(use_wandb=False, run_name=a.name)
    tmpl["environment"].update(OMP_NUM_THREADS="1", TOKENIZERS_PARALLELISM="false",
                               FLASH_ATTEN="0", HF_TOKEN=None)
    return tmpl


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    for k in ("dp", "tp", "pp", "cp"):
        p.add_argument(f"--{k}", type=int, default=1)
    p.add_argument("--pp_engine", default="1f1b", choices=["1f1b", "afab"])
    p.add_argument("--mbs", type=int, default=1)
    p.add_argument("--ga", type=int, default=4)
    p.add_argument("--layers", type=int, default=BASE["layers"])
    p.add_argument("--lr", type=float, default=BASE["lr"])
    p.add_argument("--steps", type=int, default=BASE["steps"])
    p.add_argument("--save_every", type=int, default=0)
    p.add_argument("--load", default="", help="checkpoint dir, relative to the lab root or absolute")
    p.add_argument("--rope_dtype", default="", help="lab ablation, e.g. bfloat16")
    p.add_argument("--invariant_init", type=int, default=0, help="lab: re-seed per module so init is layout independent")
    p.add_argument("--picotron", default=str(PICOTRON), help="picotron checkout to run")
    p.add_argument("--keep_ckpt", action="store_true")
    a = p.parse_args()
    if a.load:
        a.load = str((LAB / a.load).resolve()) if not os.path.isabs(a.load) else a.load
    a.picotron = str((LAB / a.picotron).resolve()) if not os.path.isabs(a.picotron) else a.picotron

    world = a.dp * a.tp * a.pp * a.cp
    run_dir = LAB / "results" / "runs" / a.name
    if run_dir.exists():
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True)
    cfg = build_config(a, run_dir)
    (run_dir / "config.json").write_text(json.dumps(cfg, indent=2))

    env = dict(os.environ, PARITY_METRICS_DIR=str(run_dir), HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1",
               HF_TOKEN="offline-placeholder", OMP_NUM_THREADS="1", FLASH_ATTEN="0",
               PYTHONHASHSEED="0")
    if a.rope_dtype:
        env["LAB_ROPE_DTYPE"] = a.rope_dtype
    if a.invariant_init:
        env["LAB_INVARIANT_INIT"] = str(a.invariant_init)
    cmd = [str(PYTHON_BIN / "torchrun"), "--nproc_per_node", str(world), "--master_port", str(29500 + os.getpid() % 1000),
           "train.py", "--config", str(run_dir / "config.json")]
    t0 = time.time()
    with open(run_dir / "stdout.log", "w") as log:
        rc = subprocess.call(cmd, cwd=a.picotron, env=env, stdout=log, stderr=subprocess.STDOUT)
    wall = time.time() - t0
    meta = {"name": a.name, "world_size": world, "args": vars(a), "returncode": rc, "wall_s": round(wall, 2),
            "picotron_commit": subprocess.run(["git", "-C", a.picotron, "rev-parse", "--short", "HEAD"],
                                              capture_output=True, text=True).stdout.strip()}
    (run_dir / "run.json").write_text(json.dumps(meta, indent=2))
    if not a.keep_ckpt and (run_dir / "ckpt").exists():
        shutil.rmtree(run_dir / "ckpt")
    n = sum(1 for _ in open(run_dir / "steps.jsonl")) if (run_dir / "steps.jsonl").exists() else 0
    print(f"{a.name}: rc={rc} world={world} steps_logged={n} wall={wall:.1f}s")
    sys.exit(rc)


if __name__ == "__main__":
    main()
