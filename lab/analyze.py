"""Summarize lab runs into CSV/Markdown tables and an SVG loss-difference chart.

Usage:
    python lab/analyze.py e1     # parity against results/runs/base
    python lab/analyze.py e2     # resume experiments
"""
import csv
import json
import math
import sys
from pathlib import Path

LAB = Path(__file__).resolve().parents[1]
RUNS = LAB / "results" / "runs"


def load_steps(name):
    p = RUNS / name / "steps.jsonl"
    if not p.exists():
        return {}
    return {r["step"]: r for r in map(json.loads, p.read_text().splitlines())}


def load_run(name):
    p = RUNS / name / "run.json"
    return json.loads(p.read_text()) if p.exists() else None


def comm_summary(name):
    """Total calls and bytes per optimizer step, summed over all ranks."""
    files = sorted((RUNS / name).glob("comm_rank*.json"))
    if not files:
        return None
    tot, steps = {}, None
    for f in files:
        d = json.loads(f.read_text())
        steps = d["steps"]
        for op, v in d["ops"].items():
            t = tot.setdefault(op, [0, 0])
            t[0] += v["calls"]
            t[1] += v["bytes"]
    steps = max(steps or 1, 1)
    return {op: {"calls_per_step": c / steps, "MB_per_step": b / steps / 1e6} for op, (c, b) in sorted(tot.items())}


def median(xs):
    xs = sorted(xs)
    n = len(xs)
    return (xs[n // 2] if n % 2 else (xs[n // 2 - 1] + xs[n // 2]) / 2) if n else float("nan")


E1 = [
    ("base_repeat", "baseline, second run", "determinism"),
    ("dp2", "DP=2", "parallel"), ("dp4", "DP=4", "parallel"),
    ("tp2", "TP=2", "parallel"), ("tp4", "TP=4", "parallel"),
    ("pp2_afab", "PP=2 (AFAB)", "parallel"), ("pp2_1f1b", "PP=2 (1F1B)", "parallel"),
    ("pp4_1f1b", "PP=4 (1F1B)", "parallel"),
    ("cp2", "CP=2", "parallel"),
    ("dp2_tp2_pp2", "DP=2 x TP=2 x PP=2", "parallel"),
    ("tp2_pp2_cp2", "TP=2 x PP=2 x CP=2", "parallel"),
    ("ctrl_mbs4", "control: 1 micro-batch of 4", "control"),
    ("ctrl_rope_bf16", "control: bf16 RoPE (upstream behaviour)", "control"),
    ("ctrl_lr_1pct", "control: learning rate +1%", "control"),
]


def e1(variant="up"):
    pre = f"{variant}_"
    base = load_steps(pre + "base")
    assert base, f"run {pre}base first"
    base_time = median([r["step_time_s"] for s, r in base.items() if s > 1])
    rows = []
    for name, label, kind in E1:
        name = pre + name
        st, meta = load_steps(name), load_run(name)
        if meta is None:
            continue
        if not st:
            rows.append({"config": name, "label": label, "kind": kind, "status": "missing" if meta is None else f"failed rc={meta['returncode']}"})
            continue
        common = sorted(set(st) & set(base))
        diffs = [abs(st[s]["loss"] - base[s]["loss"]) for s in common]
        rel = [abs(st[s]["loss"] - base[s]["loss"]) / abs(base[s]["loss"]) for s in common]
        t = median([st[s]["step_time_s"] for s in common if s > 1])
        comm = comm_summary(name) or {}
        rows.append({
            "config": name, "label": label, "kind": kind, "status": "ok",
            "world_size": meta["world_size"], "steps": len(common),
            "max_abs_dloss": max(diffs), "abs_dloss_step1": diffs[0], "abs_dloss_last": diffs[-1],
            "max_rel_dloss": max(rel), "final_loss": st[common[-1]]["loss"],
            "median_step_s": t, "slowdown_vs_base": t / base_time,
            "comm_calls_per_step": sum(v["calls_per_step"] for v in comm.values()),
            "comm_MB_per_step": sum(v["MB_per_step"] for v in comm.values()),
            "comm_breakdown": "; ".join(f"{k}: {v['calls_per_step']:.0f} calls, {v['MB_per_step']:.2f} MB" for k, v in comm.items()),
        })
    out = LAB / "results" / f"e1_parity_{variant}.csv"
    keys = sorted({k for r in rows for k in r}, key=lambda k: list(rows[0]).index(k) if k in rows[0] else 99)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)

    md = ["| Config | Processes | Max abs. loss diff (20 steps) | Diff at step 20 | Median step time vs baseline | Comm per step (all ranks) |",
          "| --- | ---: | ---: | ---: | ---: | --- |"]
    for r in rows:
        if r["status"] != "ok":
            md.append(f"| {r['label']} | – | {r['status']} | – | – | – |")
            continue
        md.append(f"| {r['label']} | {r['world_size']} | {r['max_abs_dloss']:.2e} | {r['abs_dloss_last']:.2e} | "
                  f"{r['slowdown_vs_base']:.2f}x | {r['comm_MB_per_step']:.1f} MB, {r['comm_calls_per_step']:.0f} calls |")
    md.append("")
    md.append(f"Baseline: 1 process, final loss {base[max(base)]['loss']:.4f}, median step {base_time:.2f} s.")
    (LAB / "results" / f"e1_parity_{variant}.md").write_text("\n".join(md) + "\n")
    svg_lines(rows, base, variant)
    print("\n".join(md))


def svg_lines(rows, base, variant):
    """Log-scale |loss - baseline| per step, one polyline per config."""
    W, H, L, R, T, B = 760, 420, 70, 230, 20, 40
    lo, hi = -9, 0  # log10 range
    steps = sorted(base)
    xs = lambda s: L + (s - steps[0]) / max(steps[-1] - steps[0], 1) * (W - L - R)
    ys = lambda v: T + (hi - max(min(math.log10(max(v, 1e-12)), hi), lo)) / (hi - lo) * (H - T - B)
    colors = {"determinism": "#7a7a7a", "parallel": "#1f6f8b", "control": "#c2571a"}
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" font-family="system-ui,sans-serif" font-size="11">',
           f'<rect width="{W}" height="{H}" fill="#fff"/>']
    for e in range(lo, hi + 1):
        y = ys(10 ** e)
        out.append(f'<line x1="{L}" x2="{W-R}" y1="{y:.1f}" y2="{y:.1f}" stroke="#e5e5e5"/>')
        out.append(f'<text x="{L-6}" y="{y+4:.1f}" text-anchor="end" fill="#555">1e{e}</text>')
    for s in steps[::max(len(steps)//10, 1)] + [steps[-1]]:
        out.append(f'<text x="{xs(s):.1f}" y="{H-B+16}" text-anchor="middle" fill="#555">{s}</text>')
    out.append(f'<text x="{(L+W-R)/2}" y="{H-6}" text-anchor="middle" fill="#333">optimizer step</text>')
    out.append(f'<text x="14" y="{(T+H-B)/2}" transform="rotate(-90 14 {(T+H-B)/2})" text-anchor="middle" fill="#333">|loss − baseline loss| (0 shown at 1e-9)</text>')
    ly = T + 4
    for r in rows:
        if r.get("status") != "ok":
            continue
        st = load_steps(r["config"])
        pts = " ".join(f"{xs(s):.1f},{ys(abs(st[s]['loss']-base[s]['loss'])):.1f}" for s in steps if s in st)
        c = colors[r["kind"]]
        dash = ' stroke-dasharray="4 3"' if r["kind"] == "control" else ""
        out.append(f'<polyline points="{pts}" fill="none" stroke="{c}" stroke-width="1.4" opacity="0.85"{dash}/>')
        out.append(f'<line x1="{W-R+10}" x2="{W-R+28}" y1="{ly}" y2="{ly}" stroke="{c}" stroke-width="2"{dash}/>')
        out.append(f'<text x="{W-R+33}" y="{ly+4}" fill="#333">{r["label"][:34]}</text>')
        ly += 15
    out.append("</svg>")
    (LAB / "results" / f"e1_loss_diff_{variant}.svg").write_text("\n".join(out))


def init_stats(name):
    """Std of each parameter, pooled over TP shards: sqrt(sum sumsq / sum numel)."""
    agg = {}
    for f in sorted((RUNS / name).glob("init_rank*.json")):
        for r in json.loads(f.read_text()):
            key = r["name"].replace("module.", "")
            n = 1
            for d in r["shape"]:
                n *= d
            a = agg.setdefault(key, [0.0, 0])
            a[0] += r["sumsq"]
            a[1] += n
    return {k: math.sqrt(v[0] / v[1]) for k, v in agg.items()}


def init():
    md = ["| Run | out_proj std / single process | down_proj std / single process | q_proj std / single process |",
          "| --- | ---: | ---: | ---: |"]
    for variant in ("up", "tpfix"):
        ref = init_stats(f"{variant}_base")
        if not ref:
            continue
        for tp in (2, 4):
            st = init_stats(f"{variant}_tp{tp}")
            if not st:
                continue
            def ratio(part):
                ks = [k for k in ref if part in k and k in st]
                rs = [st[k] / ref[k] for k in ks]
                return sum(rs) / len(rs) if rs else float("nan")
            label = {"up": "upstream", "tpfix": "with TP-init fix"}[variant]
            md.append(f"| TP={tp}, {label} | {ratio('out_proj'):.3f} | {ratio('down_proj'):.3f} | {ratio('q_proj'):.3f} |")
    md.append("")
    md.append("Expected for a layout-independent init: 1.000. sqrt(2) = 1.414, sqrt(4) = 2.000.")
    (LAB / "results" / "e1_init_scale.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


def e2():
    rows = []
    groups = json.loads((LAB / "lab" / "e2_groups.json").read_text())
    md = ["| Scenario | Processes | Steps compared | Max abs. loss diff vs continuous | Resumed step 11 loss | Continuous step 11 loss | Continuous step 1 loss |",
          "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for g in groups:
        cont, res = load_steps(g["continuous"]), load_steps(g["resumed"])
        meta = load_run(g["resumed"])
        if not cont or not res:
            md.append(f"| {g['label']} | – | missing | – | – | – | – |")
            continue
        common = sorted(set(cont) & set(res))
        diffs = [abs(res[s]["loss"] - cont[s]["loss"]) for s in common]
        first = common[0]
        rows.append({"scenario": g["label"], "max_abs_dloss": max(diffs), "steps": len(common)})
        md.append(f"| {g['label']} | {meta['world_size']} | {first}–{common[-1]} | {max(diffs):.2e} | "
                  f"{res[first]['loss']:.6f} | {cont[first]['loss']:.6f} | {cont[1]['loss']:.6f} |")
    (LAB / "results" / "e2_resume.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "e1":
        e1(sys.argv[2] if len(sys.argv) > 2 else "up")
    else:
        {"e2": e2, "init": init}[cmd]()
