#!/usr/bin/env python3
from __future__ import annotations
import argparse
import csv
import re
import sys
from datetime import datetime
from pathlib import Path

RE_CPU_POWER = re.compile(r"CPU Power:\s+(\d+)\s*mW")
RE_GPU_POWER = re.compile(r"GPU Power:\s+(\d+)\s*mW")
RE_ANE_POWER = re.compile(r"ANE Power:\s+(\d+)\s*mW")
RE_COMBINED = re.compile(r"Combined Power \(CPU \+ GPU \+ ANE\):\s+(\d+)\s*mW")

RE_SAMPLE_HEADER = re.compile(
    r"\*\*\* Sampled system activity \((.+?)\)\s+\([\d.]+ms elapsed\)"
)

TIMESTAMP_FORMATS = [
    "%a %b %d %H:%M:%S %Y %z",
    "%Y-%m-%d %H:%M:%S %z",
    "%a %b %d %H:%M:%S %Y",
]

def parse_timestamp(ts_str: str) -> tuple[str, float | None]:
    ts_str = ts_str.strip()
    for fmt in TIMESTAMP_FORMATS:
        try:
            dt = datetime.strptime(ts_str, fmt)
            if dt.tzinfo is None:
                dt = dt.astimezone()
            return dt.isoformat(), dt.timestamp()
        except ValueError:
            continue
    return ts_str, None

def parse_file(path: str | Path) -> list[dict]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Powermetrics file not found: {path}")

    samples = []
    current_sample = None

    with open(path, "r", errors="replace") as f:
        for line in f:
            m_header = RE_SAMPLE_HEADER.search(line)
            if m_header:
                if current_sample is not None and current_sample["cpu_mw"] is not None:
                    samples.append(current_sample)
                ts_str = m_header.group(1)
                iso, unix = parse_timestamp(ts_str)
                current_sample = {
                    "timestamp_raw": ts_str,
                    "timestamp_iso": iso,
                    "timestamp_unix": unix,
                    "cpu_mw": None,
                    "gpu_mw": None,
                    "ane_mw": None,
                    "combined_mw": None,
                }
                continue

            if current_sample is None:
                continue

            m = RE_CPU_POWER.search(line)
            if m:
                current_sample["cpu_mw"] = int(m.group(1))
                continue

            m = RE_GPU_POWER.search(line)
            if m:
                current_sample["gpu_mw"] = int(m.group(1))
                continue

            m = RE_ANE_POWER.search(line)
            if m:
                current_sample["ane_mw"] = int(m.group(1))
                continue

            m = RE_COMBINED.search(line)
            if m:
                current_sample["combined_mw"] = int(m.group(1))
                continue

    if current_sample is not None and current_sample["cpu_mw"] is not None:
        samples.append(current_sample)

    return samples

def filter_window(samples: list[dict], t_start: float, t_end: float) -> list[dict]:
    return [
        s for s in samples
        if s["timestamp_unix"] is not None
        and t_start <= s["timestamp_unix"] <= t_end
    ]

def average_power(samples: list[dict], field: str = "cpu_mw") -> float | None:
    vals = [s[field] for s in samples if s[field] is not None]
    if not vals:
        return None
    return sum(vals) / len(vals)

def to_csv(samples: list[dict], output: Path) -> None:
    if not samples:
        print("WARNING: no samples to write", file=sys.stderr)
        return
    fields = ["timestamp_raw", "timestamp_iso", "timestamp_unix",
              "cpu_mw", "gpu_mw", "ane_mw", "combined_mw"]
    with open(output, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(samples)

def main() -> int:
    ap = argparse.ArgumentParser(description="Parser for macOS powermetrics output (text format).")
    ap.add_argument("input", help="Path to powermetrics text output")
    ap.add_argument("--output", "-o", default=None,
                    help="CSV output path (default: <input>.csv)")
    ap.add_argument("--summary", action="store_true",
                    help="Print summary instead of writing CSV")
    args = ap.parse_args()

    samples = parse_file(args.input)
    if not samples:
        print("No samples parsed", file=sys.stderr)
        return 1

    if args.summary:
        cpu_vals = [s["cpu_mw"] for s in samples if s["cpu_mw"] is not None]
        combined_vals = [s["combined_mw"] for s in samples if s["combined_mw"] is not None]
        print(f"Samples parsed: {len(samples)}")
        if cpu_vals:
            print(f"CPU mW: min={min(cpu_vals)} max={max(cpu_vals)} "
                  f"mean={sum(cpu_vals)/len(cpu_vals):.1f}")
        if combined_vals:
            print(f"Combined mW: min={min(combined_vals)} max={max(combined_vals)} "
                  f"mean={sum(combined_vals)/len(combined_vals):.1f}")
        first = samples[0]
        last = samples[-1]
        print(f"Time range: {first['timestamp_iso']} -> {last['timestamp_iso']}")
        n_parsed = sum(1 for s in samples if s["timestamp_unix"] is not None)
        print(f"Timestamps successfully parsed: {n_parsed}/{len(samples)}")
        return 0

    output = args.output or (Path(args.input).with_suffix(".csv"))
    to_csv(samples, Path(output))
    print(f"Wrote {len(samples)} samples to {output}")
    return 0

if __name__ == "__main__":
    sys.exit(main())
