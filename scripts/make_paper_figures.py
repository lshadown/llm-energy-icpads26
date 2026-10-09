#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, NullFormatter
import numpy as np
import pandas as pd

TEXT_WIDTH_IN = 7.16  # IEEE two-column text width

PLATFORMS = ["M2 Pro", "Xeon Gold 6326", "BPI-F3 K1"]
ISA = {
    "M2 Pro": "ARM NEON",
    "Xeon Gold 6326": "x86 AVX-512-VNNI",
    "BPI-F3 K1": "RISC-V RVV+zvfh",
}
PLATFORM_STYLE = {
    "M2 Pro": dict(color="#6E7B80", marker="o", linestyle="-"),
    "Xeon Gold 6326": dict(color="#0071C5", marker="s", linestyle="--"),
    "BPI-F3 K1": dict(color="#1E9E5A", marker="D", linestyle=":"),
}
# (model, quant) -> style, shared across panels of the power figure
SERIES_STYLE = {
    ("Llama-3.2-1B", "Q4_K_M"): dict(color="#D55E00", marker="o", linestyle="-"),
    ("Llama-3.2-1B", "Q8_0"): dict(color="#0072B2", marker="s", linestyle="--"),
    ("Llama-3.2-3B", "Q4_K_M"): dict(color="#009E73", marker="^", linestyle="-."),
    ("Qwen2.5-1.5B", "Q4_K_M"): dict(color="#CC79A7", marker="D", linestyle=":"),
    ("TinyLlama-1.1B", "Q4_K_M"): dict(color="#555555", marker="v", linestyle=(0, (5, 1))),
}
COL_INCREASE = "#C44E52"
COL_DECREASE = "#55A868"


def setup_style() -> None:
    plt.rcParams.update({
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
        "font.size": 8,
        "axes.titlesize": 8,
        "axes.labelsize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 6.5,
        "axes.linewidth": 0.6,
        "lines.linewidth": 1.1,
        "lines.markersize": 4,
        "grid.linewidth": 0.4,
        "grid.alpha": 0.35,
        "axes.grid": True,
        "axes.axisbelow": True,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "savefig.dpi": 300,
    })


def _first(df: pd.DataFrame, names: list[str]) -> str:
    for n in names:
        if n in df.columns:
            return n
    raise KeyError(f"none of {names} in columns")


def load_all(data_dir: Path) -> pd.DataFrame:
    sources = {
        "M2 Pro": "mac_v2_aggregated.csv",
        "Xeon Gold 6326": "linux_aggregated.csv",
        "BPI-F3 K1": "bpi_aggregated.csv",
    }
    frames = []
    for platform, fname in sources.items():
        df = pd.read_csv(data_dir / fname)
        out = pd.DataFrame({
            "platform": platform,
            "model": df["model"].str.replace("-Instruct", "", regex=False),
            "quant": df["quant"],
            "threads": df["threads"],
            "n_prompt": df["n_prompt"],
            "E_inf": df[_first(df, ["energy_inference_total_J_mean", "energy_inference_J_mean"])],
            "load_W": df[_first(df, ["load_total_W_mean", "load_W_mean_mean", "load_W_mean"])],
            "decode_tps": df[_first(df, ["decode_tps_mean_mean", "decode_tps_mean"])],
            "duration_s": df[_first(df, ["duration_s_mean", "duration_s"])],
        })
        frames.append(out)
    return pd.concat(frames, ignore_index=True)


def fig_power_scaling(df: pd.DataFrame, out: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(TEXT_WIDTH_IN, 2.25))
    for ax, platform in zip(axes, PLATFORMS):
        sub = df[df["platform"] == platform]
        for (model, quant), style in SERIES_STYLE.items():
            grp = sub[(sub["model"] == model) & (sub["quant"] == quant)]
            if grp.empty:
                continue
            agg = grp.groupby("threads")["load_W"].mean().sort_index()
            ax.plot(agg.index, agg.values, label=f"{model} {quant}", **style)
        ax.set_xticks(sorted(sub["threads"].unique()))
        ax.set_xlabel("Threads")
        ax.set_title(f"{platform} ({ISA[platform]})")
        ax.legend(loc="lower right", frameon=True, framealpha=0.9, borderpad=0.3,
                  handlelength=2.6)
    axes[0].set_ylabel("Load power (W)")
    fig.tight_layout(pad=0.4, w_pad=1.0)
    fig.savefig(out / "compare_power_scaling.pdf")
    plt.close(fig)


def p3_deltas(df: pd.DataFrame) -> pd.DataFrame:
    sub = df[df["model"] == "Llama-3.2-1B"]
    piv = sub.pivot_table(index=["platform", "threads", "n_prompt"], columns="quant",
                          values="E_inf").dropna().reset_index()
    piv["delta_pct"] = 100.0 * (piv["Q4_K_M"] - piv["Q8_0"]) / piv["Q8_0"]
    return piv


def fig_p3_headline(df: pd.DataFrame, out: Path) -> pd.DataFrame:
    d = p3_deltas(df)
    prompts = sorted(d["n_prompt"].unique())
    fig, axes = plt.subplots(1, len(prompts), figsize=(TEXT_WIDTH_IN, 2.45), sharey=True)
    rng = np.random.default_rng(0)
    hatches = {True: "//", False: ""}  # positive bars are hatched for greyscale print
    for ax, n_prompt in zip(axes, prompts):
        sub = d[d["n_prompt"] == n_prompt]
        for xi, platform in enumerate(PLATFORMS):
            vals = sub[sub["platform"] == platform]["delta_pct"].to_numpy()
            m = vals.mean()
            s = vals.std() if len(vals) > 1 else 0.0  # population SD, as in the submitted figure
            pos = m > 0
            ax.bar(xi, m, width=0.6, color=COL_INCREASE if pos else COL_DECREASE, alpha=0.85,
                   edgecolor="black", linewidth=0.6, hatch=hatches[pos], zorder=2)
            ax.errorbar(xi, m, yerr=s, fmt="none", ecolor="black", elinewidth=0.8,
                        capsize=3, capthick=0.8, zorder=4)
            jitter = rng.uniform(-0.10, 0.10, size=len(vals))
            ax.scatter(xi + jitter, vals, s=10, color="white", edgecolor="black",
                       linewidth=0.6, zorder=5)
            if pos:
                ax.text(xi, max(m + s, vals.max()) + 2.5, f"{m:+.1f}%", ha="center",
                        va="bottom", fontsize=8, fontweight="bold")
            else:
                ax.text(xi, min(m - s, vals.min()) - 2.5, f"{m:+.1f}%", ha="center",
                        va="top", fontsize=8, fontweight="bold")
        ax.axhline(0, color="black", linewidth=0.8, zorder=3)
        ax.set_xticks(range(len(PLATFORMS)))
        ax.set_xticklabels([f"{p}\n({ISA[p]})" for p in PLATFORMS])
        ax.set_title(f"Prompt = {n_prompt} tokens")
        ax.set_ylim(-55, 45)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel(r"$\Delta E_{\mathrm{inf}}$ (%), Q4_K_M vs Q8_0")
    fig.tight_layout(pad=0.4, w_pad=1.0)
    fig.savefig(out / "compare_P3_headline.pdf")
    plt.close(fig)
    return d


def fig_energy_per_token(df: pd.DataFrame, out: Path) -> pd.DataFrame:
    eff = df[(df["model"] == "Llama-3.2-1B") & (df["quant"] == "Q4_K_M")].copy()
    eff["j_per_tok"] = eff["E_inf"] / (eff["duration_s"] * eff["decode_tps"])
    fig, (ax_lin, ax_log) = plt.subplots(1, 2, figsize=(TEXT_WIDTH_IN, 2.5))
    for ax, scale in ((ax_lin, "linear"), (ax_log, "log")):
        for platform in PLATFORMS:
            agg = eff[eff["platform"] == platform].groupby("threads")["j_per_tok"].mean().sort_index()
            ax.plot(agg.index, agg.values, label=f"{platform} ({ISA[platform]})",
                    markersize=5, linewidth=1.4, markeredgecolor="black", markeredgewidth=0.5,
                    **PLATFORM_STYLE[platform])
        ax.set_xlabel("Threads")
        ax.set_xticks([2, 4, 6, 8, 16])
        ax.set_ylabel("Net energy per decoded token (J)")
        if scale == "log":
            ax.set_yscale("log")
            ax.set_yticks([0.2, 0.3, 0.5, 1.0])
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
            ax.yaxis.set_minor_formatter(NullFormatter())
            ax.set_title("Log scale")
            ax.grid(True, which="both")
        else:
            ax.set_title("Linear scale")
        ax.legend(loc="best", handlelength=2.8)
    fig.tight_layout(pad=0.4, w_pad=1.2)
    fig.savefig(out / "compare_energy_per_token.pdf")
    plt.close(fig)
    return eff


def main() -> int:
    root = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data-dir", type=Path, default=root / "data" / "processed")
    ap.add_argument("--out-dir", type=Path, default=root / "paper" / "manuscript" / "figures")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    setup_style()
    df = load_all(args.data_dir)
    fig_power_scaling(df, args.out_dir)
    d = fig_p3_headline(df, args.out_dir)
    eff = fig_energy_per_token(df, args.out_dir)

    print("P3 mean delta by platform and prompt (%):")
    print(d.groupby(["platform", "n_prompt"])["delta_pct"].mean().round(1).unstack().to_string())
    print("\nP7 mean J/tok by platform:")
    print(eff.groupby("platform")["j_per_tok"].mean().round(3).to_string())
    print(f"\nWrote 3 figures to {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
