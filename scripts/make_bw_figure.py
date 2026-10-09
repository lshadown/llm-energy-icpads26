#!/usr/bin/env python3
from __future__ import annotations
import argparse
import glob
import json
import statistics as st
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

COLORS = {"Q8_0": "#1f77b4", "Q4_K_M": "#ff7f0e"}
MARKERS = {"Q8_0": "o", "Q4_K_M": "s"}
QUANT_ORDER = ["Q8_0", "Q4_K_M"]

def load_rows(pattern: str):
    paths = sorted(glob.glob(pattern)) if any(c in pattern for c in "*?[") else [pattern]
    rows = []
    for p in paths:
        with open(p) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if r.get("status") != "OK" or r.get("is_warmup"):
                    continue
                rows.append(r)
    return rows

def extract_bw(rows, model_name: str):
    data = defaultdict(lambda: defaultdict(list))
    threads_seen, prompts_seen, quants_seen = set(), set(), set()
    for r in rows:
        cfg = r.get("config", {})
        if cfg.get("model_name") != model_name:
            continue
        bw = (r.get("load", {}) or {}).get("bandwidth") or {}
        gbps = bw.get("total_gbps")
        if gbps is None:
            continue
        q = cfg.get("quantization")
        t = cfg.get("threads")
        p = cfg.get("n_prompt")
        data[(q, p)][t].append(gbps)
        threads_seen.add(t); prompts_seen.add(p); quants_seen.add(q)
    return data, sorted(threads_seen), sorted(prompts_seen), quants_seen

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True,
                    help="path or glob to linux_bw_results_*.jsonl")
    ap.add_argument("--model", default="Llama-3.2-1B-Instruct")
    ap.add_argument("--out", default="xeon_memtraffic.png")
    ap.add_argument("--title", default=None)
    args = ap.parse_args()

    rows = load_rows(args.results)
    if not rows:
        print("No usable rows found in", args.results)
        return 1

    data, threads, prompts, quants = extract_bw(rows, args.model)
    if not data:
        print(f"No bandwidth rows for model {args.model}")
        return 1
    quants = [q for q in QUANT_ORDER if q in quants] or sorted(quants)

    plt.rcParams.update({
        "font.size": 11, "axes.grid": True, "grid.alpha": 0.3,
        "axes.spines.top": False, "axes.spines.right": False,
    })
    n_panels = len(prompts)
    fig, axes = plt.subplots(1, n_panels, figsize=(6.4 * n_panels, 4.6),
                             sharey=True, squeeze=False)
    axes = axes[0]

    n_runs = 0
    for pi, p in enumerate(prompts):
        ax = axes[pi]
        for q in quants:
            tvals, means, stds = [], [], []
            for t in threads:
                vals = data.get((q, p), {}).get(t, [])
                if not vals:
                    continue
                tvals.append(t)
                means.append(st.mean(vals))
                stds.append(st.pstdev(vals) if len(vals) > 1 else 0.0)
                n_runs = max(n_runs, len(vals))
            if not tvals:
                continue
            ax.errorbar(tvals, means, yerr=stds, label=q,
                        color=COLORS.get(q, None), marker=MARKERS.get(q, "o"),
                        markersize=7, linewidth=2, capsize=4)
        ax.set_title(f"Prompt = {p}")
        ax.set_xlabel("Threads")
        ax.set_xticks(threads)
        if pi == 0:
            ax.set_ylabel("Memory bandwidth (GB/s)")
        ax.legend(title=None, frameon=False)

    title = args.title or (
        f"Memory Traffic: Q4_K_M vs Q8_0 ({args.model}, Xeon Gold 6326, "
        f"n={n_runs}, error bars = std)"
    )
    fig.suptitle(title, fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(args.out, dpi=150, bbox_inches="tight")
    print(f"Wrote {args.out}")

    print(f"\n{args.model}: Q8_0/Q4_K_M bandwidth ratio at matched config")
    print(f"{'prompt':>8}{'threads':>9}{'Q8 GB/s':>9}{'Q4 GB/s':>9}{'ratio':>7}")
    ratios = []
    for p in prompts:
        for t in threads:
            v8 = data.get(("Q8_0", p), {}).get(t, [])
            v4 = data.get(("Q4_K_M", p), {}).get(t, [])
            if v8 and v4:
                m8, m4 = st.mean(v8), st.mean(v4)
                ratios.append(m8 / m4)
                print(f"{p:>8}{t:>9}{m8:>9.2f}{m4:>9.2f}{m8/m4:>7.3f}")
    if ratios:
        print(f"\nQ8 moves on average {100*(st.mean(ratios)-1):.1f}% more DRAM "
              f"traffic than Q4 (range {100*(min(ratios)-1):.1f}-"
              f"{100*(max(ratios)-1):.1f}%).")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
