#!/usr/bin/env python3
from __future__ import annotations
import argparse
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from parse_powermetrics import parse_file, filter_window, average_power

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_LLAMA_BENCH = PROJECT_ROOT / "llama.cpp" / "build" / "bin" / "llama-bench"
DEFAULT_MODELS_DIR = PROJECT_ROOT / "models"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "raw"

def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()

def check_sudo() -> bool:
    try:
        r = subprocess.run(["sudo", "-n", "true"], capture_output=True, timeout=2)
        return r.returncode == 0
    except Exception:
        return False

def start_powermetrics(output_path: Path, interval_ms: int = 500) -> subprocess.Popen:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists():
        try:
            output_path.unlink()
        except PermissionError:
            subprocess.run(["sudo", "rm", "-f", str(output_path)],
                           check=False, capture_output=True)

    proc = subprocess.Popen(
        [
            "sudo", "powermetrics",
            "--samplers", "cpu_power",
            "-i", str(interval_ms),
            "--output-file", str(output_path),
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return proc

def stop_powermetrics(proc: subprocess.Popen, output_path: Path,
                      timeout: float = 5.0) -> None:
    try:
        proc.terminate()
        proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        try:
            proc.kill()
            proc.wait(timeout=2)
        except Exception:
            pass

    if output_path.exists():
        try:
            subprocess.run(["sudo", "chmod", "a+r", str(output_path)],
                           check=False, capture_output=True)
        except Exception:
            pass

def measure_idle_baseline(
    output_path: Path,
    duration_s: float = 60.0,
    pre_warmup_s: float = 5.0,
    powermetrics_interval_ms: int = 500,
) -> dict:
    print(f"  [+] Starting powermetrics for idle -> {output_path.name}")
    pm_proc = start_powermetrics(output_path, interval_ms=powermetrics_interval_ms)

    try:
        print(f"  [+] Powermetrics warmup ({pre_warmup_s}s)...")
        time.sleep(pre_warmup_s)
        t_start = time.time()
        print(f"  [+] Idle window ({duration_s}s)...")
        time.sleep(duration_s)
        t_end = time.time()
    finally:
        stop_powermetrics(pm_proc, output_path)

    if not output_path.exists() or output_path.stat().st_size == 0:
        raise RuntimeError(f"Idle baseline output empty: {output_path}")

    samples = parse_file(output_path)
    window_samples = filter_window(samples, t_start, t_end)

    if not window_samples:
        raise RuntimeError(
            f"No idle samples in window. Total parsed: {len(samples)}"
        )

    cpu_vals = [s["cpu_mw"] for s in window_samples if s["cpu_mw"] is not None]
    combined_vals = [s["combined_mw"] for s in window_samples if s["combined_mw"] is not None]

    return {
        "timestamp_iso": now_iso(),
        "window_start": t_start,
        "window_end": t_end,
        "duration_s": t_end - t_start,
        "samples_in_window": len(window_samples),
        "samples_total_parsed": len(samples),
        "cpu_mw_mean": sum(cpu_vals) / len(cpu_vals) if cpu_vals else None,
        "cpu_mw_min": min(cpu_vals) if cpu_vals else None,
        "cpu_mw_max": max(cpu_vals) if cpu_vals else None,
        "cpu_mw_p50": sorted(cpu_vals)[len(cpu_vals)//2] if cpu_vals else None,
        "combined_mw_mean": (sum(combined_vals) / len(combined_vals)
                             if combined_vals else None),
    }

def run_llama_bench(
    llama_bench: Path,
    model: Path,
    n_prompt: int,
    n_gen: int,
    threads: int,
    reps: int,
) -> tuple[list[dict], float, float]:
    cmd = [
        str(llama_bench),
        "-m", str(model),
        "-p", str(n_prompt),
        "-n", str(n_gen),
        "-t", str(threads),
        "-r", str(reps),
        "-o", "json",
        "-ngl", "0",
    ]
    t_start = time.time()
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
    t_end = time.time()

    if result.returncode != 0:
        raise RuntimeError(
            f"llama-bench failed (code {result.returncode}): "
            f"{result.stderr[:1000]}"
        )

    out = result.stdout
    json_start = out.find("[")
    if json_start < 0:
        raise RuntimeError(f"No JSON in output: {out[:500]}")
    parsed = json.loads(out[json_start:])
    return parsed, t_start, t_end

def measure_load(
    config: dict,
    model_path: Path,
    llama_bench: Path,
    output_dir: Path,
    run_id: str,
    powermetrics_interval_ms: int = 500,
    is_warmup: bool = False,
) -> dict:
    energy_log = output_dir / f"energy_{run_id}.txt"

    print(f"  [+] Starting powermetrics -> {energy_log.name}")
    pm_proc = start_powermetrics(energy_log, interval_ms=powermetrics_interval_ms)

    try:
        time.sleep(1.5)
        print(f"  [+] Running llama-bench...")
        bench_results, t_bench_start, t_bench_end = run_llama_bench(
            llama_bench=llama_bench,
            model=model_path,
            n_prompt=config["n_prompt"],
            n_gen=config["n_gen"],
            threads=config["threads"],
            reps=config["reps"],
        )
        time.sleep(1.0)
    finally:
        stop_powermetrics(pm_proc, energy_log)

    if not energy_log.exists() or energy_log.stat().st_size == 0:
        return {
            "run_id": run_id,
            "config": config,
            "model_path": str(model_path),
            "status": "ERROR",
            "error": f"powermetrics output empty",
            "bench_results": bench_results,
            "is_warmup": is_warmup,
        }

    samples = parse_file(energy_log)
    if not samples:
        return {
            "run_id": run_id,
            "config": config,
            "model_path": str(model_path),
            "status": "ERROR",
            "error": f"No samples parsed",
            "bench_results": bench_results,
            "is_warmup": is_warmup,
        }

    load_samples = filter_window(samples, t_bench_start, t_bench_end)

    return {
        "run_id": run_id,
        "timestamp_iso": now_iso(),
        "config": config,
        "model_path": str(model_path),
        "status": "OK",
        "is_warmup": is_warmup,
        "bench_results": bench_results,
        "load": {
            "bench_duration_s": t_bench_end - t_bench_start,
            "load_cpu_mw_mean": average_power(load_samples, "cpu_mw"),
            "load_combined_mw_mean": average_power(load_samples, "combined_mw"),
            "load_sample_count": len(load_samples),
            "total_samples_parsed": len(samples),
        },
        "timestamps": {
            "bench_window_start": t_bench_start,
            "bench_window_end": t_bench_end,
        },
    }

def compute_energy(load_result: dict, idle_baseline: dict) -> dict:
    if load_result["status"] != "OK":
        return load_result

    load = load_result["load"]
    P_load = load["load_cpu_mw_mean"]
    P_idle = idle_baseline["cpu_mw_mean"]
    dur = load["bench_duration_s"]

    energy_total_J = None
    energy_inference_J = None
    if P_load is not None:
        energy_total_J = (P_load / 1000.0) * dur
        if P_idle is not None:
            energy_inference_J = ((P_load - P_idle) / 1000.0) * dur

    load_result["energy"] = {
        "idle_cpu_mw_global": P_idle,
        "load_cpu_mw_mean": P_load,
        "bench_duration_s": dur,
        "energy_total_J": energy_total_J,
        "energy_inference_J": energy_inference_J,
        "load_sample_count": load["load_sample_count"],
    }
    return load_result

def iter_configs(sweep_config: dict):
    models_dir = Path(sweep_config.get("models_dir", DEFAULT_MODELS_DIR))
    if not models_dir.is_absolute():
        models_dir = PROJECT_ROOT / models_dir
    base = {
        "n_prompt": sweep_config.get("n_prompt", 512),
        "n_gen": sweep_config.get("n_gen", 128),
        "reps": sweep_config.get("reps", 5),
    }

    for model_spec in sweep_config["models"]:
        model_path = models_dir / model_spec["file"]
        for threads in sweep_config["threads"]:
            for n_prompt in sweep_config.get("n_prompt_list", [base["n_prompt"]]):
                for n_gen in sweep_config.get("n_gen_list", [base["n_gen"]]):
                    config = {
                        "model_name": model_spec["name"],
                        "quantization": model_spec.get("quantization", "unknown"),
                        "model_file": model_spec["file"],
                        "threads": threads,
                        "n_prompt": n_prompt,
                        "n_gen": n_gen,
                        "reps": base["reps"],
                    }
                    yield config, model_path

def get_warmup_config(sweep_config: dict):
    if "warmup" not in sweep_config:
        return None, None
    w = sweep_config["warmup"]
    models_dir = Path(sweep_config.get("models_dir", DEFAULT_MODELS_DIR))
    if not models_dir.is_absolute():
        models_dir = PROJECT_ROOT / models_dir
    return {
        "model_name": w.get("name", "warmup"),
        "quantization": w.get("quantization", "Q4_K_M"),
        "model_file": w["file"],
        "threads": w.get("threads", 4),
        "n_prompt": w.get("n_prompt", 512),
        "n_gen": w.get("n_gen", 64),
        "reps": w.get("reps", 2),
    }, models_dir / w["file"]

def main() -> int:
    ap = argparse.ArgumentParser(description="Mac measurement runner v3 - improved methodology.")
    ap.add_argument("--config", required=True)
    ap.add_argument("--llama-bench", default=str(DEFAULT_LLAMA_BENCH))
    ap.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--runs", type=int, default=1)
    ap.add_argument("--idle-duration-s", type=float, default=60.0)
    ap.add_argument("--final-idle", action="store_true")
    args = ap.parse_args()

    config_path = Path(args.config)
    if not config_path.exists():
        print(f"ERROR: config not found: {config_path}", file=sys.stderr)
        return 1

    with open(config_path) as f:
        sweep_config = json.load(f)

    llama_bench = Path(args.llama_bench)
    if not llama_bench.exists():
        print(f"ERROR: llama-bench not found: {llama_bench}", file=sys.stderr)
        return 1

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    configs = list(iter_configs(sweep_config))
    if args.limit:
        configs = configs[:args.limit]

    warmup_cfg, warmup_path = get_warmup_config(sweep_config)

    print(f"Sweep plan:")
    print(f"  Configurations: {len(configs)}")
    print(f"  Runs: {args.runs}")
    print(f"  Total: {len(configs) * args.runs} (+ {args.runs} warmups)")
    print(f"  Warmup: {warmup_cfg['model_file'] if warmup_cfg else 'NONE'}")
    print(f"  Idle baseline duration: {args.idle_duration_s}s")
    print()

    if args.dry_run:
        for run_i in range(args.runs):
            print(f"--- Run {run_i+1}/{args.runs} ---")
            if warmup_cfg:
                print(f"  [warmup] {warmup_cfg['model_name']} {warmup_cfg['quantization']} "
                      f"t={warmup_cfg['threads']}")
            for i, (cfg, mp) in enumerate(configs, 1):
                tag = "" if mp.exists() else "  *MISSING*"
                print(f"  [{i}/{len(configs)}] {cfg['model_name']} {cfg['quantization']} "
                      f"t={cfg['threads']} p={cfg['n_prompt']} g={cfg['n_gen']}{tag}")
        return 0

    if not check_sudo():
        print("Caching sudo credentials...")
        if subprocess.run(["sudo", "-v"]).returncode != 0:
            print("ERROR: sudo failed", file=sys.stderr)
            return 1

    ts_tag = datetime.now().strftime("%Y%m%d-%H%M%S")
    results_path = output_dir / f"mac_results_{ts_tag}.jsonl"
    meta_path = output_dir / f"mac_meta_{ts_tag}.json"
    print(f"Results: {results_path}")
    print(f"Meta:    {meta_path}")
    print()

    print("=" * 60)
    print("PHASE 1: Initial idle baseline")
    print("=" * 60)
    try:
        idle_initial = measure_idle_baseline(
            output_dir / f"idle_initial_{ts_tag}.txt",
            duration_s=args.idle_duration_s,
        )
        print(f"  CPU idle: mean={idle_initial['cpu_mw_mean']:.0f}mW "
              f"p50={idle_initial['cpu_mw_p50']}mW "
              f"min={idle_initial['cpu_mw_min']}mW "
              f"max={idle_initial['cpu_mw_max']}mW "
              f"n={idle_initial['samples_in_window']}")
    except Exception as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1

    meta = {
        "ts_tag": ts_tag,
        "config_path": str(config_path),
        "sweep_config": sweep_config,
        "args": vars(args),
        "idle_initial": idle_initial,
        "idle_final": None,
        "platform": "mac",
    }

    n_ok = 0
    n_err = 0
    n_warmup = 0

    with open(results_path, "w") as fout:
        for run_i in range(args.runs):
            print()
            print("=" * 60)
            print(f"PHASE 2: Sweep run {run_i+1}/{args.runs}")
            print("=" * 60)

            if warmup_cfg and warmup_path and warmup_path.exists():
                run_id = f"{ts_tag}_r{run_i+1}_warmup"
                print(f"[warmup] {warmup_cfg['model_name']} {warmup_cfg['quantization']} "
                      f"t={warmup_cfg['threads']}")
                try:
                    result = measure_load(
                        config=warmup_cfg,
                        model_path=warmup_path,
                        llama_bench=llama_bench,
                        output_dir=output_dir,
                        run_id=run_id,
                        is_warmup=True,
                    )
                    result["run_index"] = run_i + 1
                    result = compute_energy(result, idle_initial)
                    fout.write(json.dumps(result) + "\n")
                    fout.flush()
                    if result["status"] == "OK":
                        e = result["energy"]
                        print(f"  [WARMUP] load={e['load_cpu_mw_mean']:.0f}mW "
                              f"dur={e['bench_duration_s']:.2f}s (discarded)")
                        n_warmup += 1
                except Exception as e:
                    print(f"  [WARMUP EXCEPTION] {type(e).__name__}: {e}")

            for i, (cfg, model_path) in enumerate(configs, 1):
                run_id = f"{ts_tag}_r{run_i+1}_{i:03d}"
                print(f"[{i}/{len(configs)}] r{run_i+1} {cfg['model_name']} "
                      f"{cfg['quantization']} t={cfg['threads']} "
                      f"p={cfg['n_prompt']} g={cfg['n_gen']}")

                if not model_path.exists():
                    print(f"  [!] SKIP - model missing")
                    fout.write(json.dumps({
                        "run_id": run_id, "run_index": run_i + 1,
                        "config": cfg, "model_path": str(model_path),
                        "status": "SKIP", "error": "Model not found",
                    }) + "\n")
                    fout.flush()
                    n_err += 1
                    continue

                try:
                    result = measure_load(
                        config=cfg, model_path=model_path,
                        llama_bench=llama_bench, output_dir=output_dir,
                        run_id=run_id,
                    )
                    result["run_index"] = run_i + 1
                    result = compute_energy(result, idle_initial)
                    fout.write(json.dumps(result) + "\n")
                    fout.flush()

                    if result["status"] == "OK":
                        e = result["energy"]
                        print(f"  [OK] load={e['load_cpu_mw_mean']:.0f}mW "
                              f"dur={e['bench_duration_s']:.2f}s "
                              f"E_inf={e['energy_inference_J']:.2f}J")
                        n_ok += 1
                    else:
                        print(f"  [ERR] {result.get('error', '?')}")
                        n_err += 1
                except KeyboardInterrupt:
                    print("\nInterrupted")
                    break
                except Exception as e:
                    print(f"  [EXCEPTION] {type(e).__name__}: {e}")
                    fout.write(json.dumps({
                        "run_id": run_id, "run_index": run_i + 1,
                        "config": cfg, "model_path": str(model_path),
                        "status": "EXCEPTION",
                        "error": f"{type(e).__name__}: {e}",
                    }) + "\n")
                    fout.flush()
                    n_err += 1

    if args.final_idle:
        print()
        print("=" * 60)
        print("PHASE 3: Final idle (drift check)")
        print("=" * 60)
        try:
            idle_final = measure_idle_baseline(
                output_dir / f"idle_final_{ts_tag}.txt",
                duration_s=args.idle_duration_s,
            )
            drift = (100.0 * (idle_final['cpu_mw_mean'] - idle_initial['cpu_mw_mean'])
                     / idle_initial['cpu_mw_mean'])
            print(f"  Final idle: {idle_final['cpu_mw_mean']:.0f}mW (drift {drift:+.2f}%)")
            meta["idle_final"] = idle_final
            meta["idle_drift_pct"] = drift
        except Exception as e:
            print(f"WARNING: final idle failed: {e}")

    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)

    print()
    print("=" * 60)
    print(f"SUMMARY: OK={n_ok} ERR={n_err} warmup={n_warmup}")
    print(f"Idle baseline: {idle_initial['cpu_mw_mean']:.0f}mW")
    print(f"Results: {results_path}")
    print(f"Meta:    {meta_path}")
    print("=" * 60)
    return 0 if n_err == 0 else 2

if __name__ == "__main__":
    sys.exit(main())
