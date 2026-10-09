#!/usr/bin/env python3
from __future__ import annotations
import argparse
import json
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_LLAMA_BENCH = PROJECT_ROOT / "llama.cpp" / "build" / "bin" / "llama-bench"
DEFAULT_MODELS_DIR = PROJECT_ROOT / "models"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "raw"

DEFAULT_SOCKET_CORES = "0-30:2"
DEFAULT_TARGET_SOCKET = 0

def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()

def perf_available() -> bool:
    try:
        r = subprocess.run(
            ["perf", "list", "power/energy-pkg/"],
            capture_output=True, text=True, timeout=5
        )
        return r.returncode == 0 and "energy-pkg" in r.stdout
    except FileNotFoundError:
        return False

def _normalize_number(s: str) -> float:
    cleaned = re.sub(r"\s+", "", s).replace(",", ".")
    return float(cleaned)

def parse_perf_stat_output(output: str, target_socket: int = 0) -> dict:
    result = {
        "energy_pkg_J": None,
        "energy_ram_J": None,
        "energy_cores_J": None,
        "duration_s": None,
        "target_socket": target_socket,
        "raw_output": output,
        "all_sockets": {},
    }

    socket_pattern = re.compile(
        r"^S(\d+)\s+\d+\s+([\d.,\s]+?)\s+Joules?\s+power/energy-(pkg|ram|cores)/"
    )
    fallback_pattern = re.compile(
        r"^\s*([\d.,\s]+?)\s+Joules?\s+power/energy-(pkg|ram|cores)/"
    )
    time_pattern = re.compile(r"([\d.,\s]+?)\s+seconds\s+time\s+elapsed")

    for raw_line in output.splitlines():
        line = raw_line.strip()

        m = socket_pattern.match(line)
        if m:
            sock_idx = int(m.group(1))
            val = _normalize_number(m.group(2))
            domain = m.group(3)
            result["all_sockets"].setdefault(sock_idx, {})[f"energy_{domain}_J"] = val
            if sock_idx == target_socket:
                result[f"energy_{domain}_J"] = val
            continue

        tm = time_pattern.search(line)
        if tm:
            result["duration_s"] = _normalize_number(tm.group(1))
            continue

        if "Joules" in line:
            fm = fallback_pattern.match(line)
            if fm:
                val = _normalize_number(fm.group(1))
                domain = fm.group(2)
                if result.get(f"energy_{domain}_J") is None:
                    result[f"energy_{domain}_J"] = val

    return result

def run_perf_command(
    cmd_args: list[str],
    socket_cores: str = DEFAULT_SOCKET_CORES,
    target_socket: int = DEFAULT_TARGET_SOCKET,
    perf_events: tuple = ("power/energy-pkg/", "power/energy-ram/"),
    timeout: float = 900,
) -> dict:
    events_str = ",".join(perf_events)

    full_cmd = [
        "perf", "stat",
        "-a",
        "--per-socket",
        "-e", events_str,
        "--",
        "taskset", "-c", socket_cores,
    ] + cmd_args

    t_start = time.time()
    result = subprocess.run(
        full_cmd,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    t_end = time.time()

    combined = result.stdout + "\n" + result.stderr
    parsed = parse_perf_stat_output(combined, target_socket=target_socket)
    parsed["returncode"] = result.returncode
    parsed["wall_time_s"] = t_end - t_start
    parsed["t_start_unix"] = t_start
    parsed["t_end_unix"] = t_end
    parsed["stdout"] = result.stdout
    parsed["stderr"] = result.stderr[:2000]
    parsed["cmd"] = " ".join(full_cmd)

    return parsed

def measure_idle_baseline(
    duration_s: float = 60.0,
    socket_cores: str = DEFAULT_SOCKET_CORES,
    target_socket: int = DEFAULT_TARGET_SOCKET,
    perf_events: tuple = ("power/energy-pkg/", "power/energy-ram/"),
) -> dict:
    print(f"  [+] Measuring idle baseline ({duration_s}s, socket {target_socket})...")
    perf_result = run_perf_command(
        cmd_args=["sleep", str(duration_s)],
        socket_cores=socket_cores,
        target_socket=target_socket,
        perf_events=perf_events,
        timeout=duration_s + 30,
    )

    if perf_result["returncode"] != 0:
        raise RuntimeError(
            f"Idle perf measurement failed (code {perf_result['returncode']}):\n"
            f"stderr: {perf_result['stderr'][:500]}"
        )

    actual_duration = perf_result["duration_s"] or duration_s
    e_pkg = perf_result["energy_pkg_J"] or 0
    e_ram = perf_result["energy_ram_J"] or 0

    return {
        "timestamp_iso": now_iso(),
        "target_socket": target_socket,
        "duration_s": actual_duration,
        "energy_pkg_J": e_pkg,
        "energy_ram_J": e_ram,
        "energy_total_J": e_pkg + e_ram,
        "power_pkg_W": e_pkg / actual_duration if actual_duration else None,
        "power_ram_W": e_ram / actual_duration if actual_duration else None,
        "power_total_W": (e_pkg + e_ram) / actual_duration if actual_duration else None,
        "all_sockets": perf_result.get("all_sockets", {}),
        "raw_output": perf_result["raw_output"][:1500],
    }

def run_llama_bench(
    llama_bench: Path,
    model: Path,
    n_prompt: int,
    n_gen: int,
    threads: int,
    reps: int,
    socket_cores: str = DEFAULT_SOCKET_CORES,
    target_socket: int = DEFAULT_TARGET_SOCKET,
) -> dict:
    bench_cmd = [
        str(llama_bench),
        "-m", str(model),
        "-p", str(n_prompt),
        "-n", str(n_gen),
        "-t", str(threads),
        "-r", str(reps),
        "-o", "json",
        "-ngl", "0",
    ]

    perf_result = run_perf_command(
        cmd_args=bench_cmd,
        socket_cores=socket_cores,
        target_socket=target_socket,
    )

    if perf_result["returncode"] != 0:
        raise RuntimeError(
            f"llama-bench under perf failed (code {perf_result['returncode']}):\n"
            f"stderr: {perf_result['stderr'][:1500]}"
        )

    out = perf_result["stdout"]
    json_start = out.find("[")
    if json_start < 0:
        raise RuntimeError(f"No JSON in llama-bench output: {out[:500]}")
    bench_results = json.loads(out[json_start:])

    return {
        "bench_results": bench_results,
        "perf_result": perf_result,
    }

def measure_load(
    config: dict,
    model_path: Path,
    llama_bench: Path,
    socket_cores: str,
    target_socket: int,
    is_warmup: bool = False,
) -> dict:
    print(f"  [+] Running llama-bench under perf (taskset {socket_cores}, S{target_socket})...")

    try:
        wrapped = run_llama_bench(
            llama_bench=llama_bench,
            model=model_path,
            n_prompt=config["n_prompt"],
            n_gen=config["n_gen"],
            threads=config["threads"],
            reps=config["reps"],
            socket_cores=socket_cores,
            target_socket=target_socket,
        )
    except Exception as e:
        return {
            "config": config,
            "model_path": str(model_path),
            "status": "ERROR",
            "error": f"{type(e).__name__}: {e}",
            "is_warmup": is_warmup,
        }

    perf = wrapped["perf_result"]
    bench = wrapped["bench_results"]

    return {
        "timestamp_iso": now_iso(),
        "config": config,
        "model_path": str(model_path),
        "status": "OK",
        "is_warmup": is_warmup,
        "socket_cores": socket_cores,
        "target_socket": target_socket,
        "bench_results": bench,
        "load": {
            "duration_s": perf["duration_s"],
            "wall_time_s": perf["wall_time_s"],
            "energy_pkg_J": perf["energy_pkg_J"],
            "energy_ram_J": perf["energy_ram_J"],
            "energy_total_J": (
                (perf["energy_pkg_J"] or 0) + (perf["energy_ram_J"] or 0)
            ),
            "power_pkg_W": (
                perf["energy_pkg_J"] / perf["duration_s"]
                if perf["energy_pkg_J"] and perf["duration_s"] else None
            ),
            "power_ram_W": (
                perf["energy_ram_J"] / perf["duration_s"]
                if perf["energy_ram_J"] and perf["duration_s"] else None
            ),
            "power_total_W": (
                ((perf["energy_pkg_J"] or 0) + (perf["energy_ram_J"] or 0)) /
                perf["duration_s"]
                if perf["duration_s"] else None
            ),
            "all_sockets": perf.get("all_sockets", {}),
        },
    }

def compute_energy(load_result: dict, idle_baseline: dict) -> dict:
    if load_result["status"] != "OK":
        return load_result

    load = load_result["load"]
    duration = load["duration_s"]

    P_load_pkg = load["power_pkg_W"]
    P_idle_pkg = idle_baseline["power_pkg_W"]
    P_load_ram = load["power_ram_W"]
    P_idle_ram = idle_baseline["power_ram_W"]

    e_inf_pkg = (
        (P_load_pkg - P_idle_pkg) * duration
        if P_load_pkg is not None and P_idle_pkg is not None else None
    )
    e_inf_ram = (
        (P_load_ram - P_idle_ram) * duration
        if P_load_ram is not None and P_idle_ram is not None else None
    )
    e_inf_total = (
        (e_inf_pkg or 0) + (e_inf_ram or 0)
        if e_inf_pkg is not None or e_inf_ram is not None else None
    )

    load_result["energy"] = {
        "idle_power_pkg_W": P_idle_pkg,
        "idle_power_ram_W": P_idle_ram,
        "load_power_pkg_W": P_load_pkg,
        "load_power_ram_W": P_load_ram,
        "duration_s": duration,
        "energy_total_J": load["energy_total_J"],
        "energy_inference_pkg_J": e_inf_pkg,
        "energy_inference_ram_J": e_inf_ram,
        "energy_inference_total_J": e_inf_total,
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
    ap = argparse.ArgumentParser(description="Linux (serdelek) measurement runner using perf RAPL.")
    ap.add_argument("--config", required=True)
    ap.add_argument("--llama-bench", default=str(DEFAULT_LLAMA_BENCH))
    ap.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    ap.add_argument("--socket-cores", default=DEFAULT_SOCKET_CORES,
                    help=f"taskset -c (default: {DEFAULT_SOCKET_CORES} = socket 0 physical, no HT)")
    ap.add_argument("--target-socket", type=int, default=DEFAULT_TARGET_SOCKET,
                    help=f"Which socket to report RAPL for (default: {DEFAULT_TARGET_SOCKET})")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--runs", type=int, default=1)
    ap.add_argument("--idle-duration-s", type=float, default=60.0)
    ap.add_argument("--final-idle", action="store_true")
    args = ap.parse_args()

    if not perf_available():
        print("ERROR: perf not available or RAPL events missing", file=sys.stderr)
        return 1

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
    print(f"  Socket cores (taskset): {args.socket_cores}")
    print(f"  Target socket (RAPL): S{args.target_socket}")
    print(f"  Idle baseline: {args.idle_duration_s}s")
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

    ts_tag = datetime.now().strftime("%Y%m%d-%H%M%S")
    results_path = output_dir / f"linux_results_{ts_tag}.jsonl"
    meta_path = output_dir / f"linux_meta_{ts_tag}.json"
    print(f"Results: {results_path}")
    print(f"Meta:    {meta_path}")
    print()

    print("=" * 60)
    print("PHASE 1: Initial idle baseline")
    print("=" * 60)
    try:
        idle_initial = measure_idle_baseline(
            duration_s=args.idle_duration_s,
            socket_cores=args.socket_cores,
            target_socket=args.target_socket,
        )
        print(f"  Socket {args.target_socket} pkg power: "
              f"{idle_initial['power_pkg_W']:.2f} W "
              f"({idle_initial['energy_pkg_J']:.2f} J / {idle_initial['duration_s']:.2f}s)")
        print(f"  Socket {args.target_socket} ram power: "
              f"{idle_initial['power_ram_W']:.2f} W "
              f"({idle_initial['energy_ram_J']:.2f} J / {idle_initial['duration_s']:.2f}s)")
        print(f"  Socket {args.target_socket} total: "
              f"{idle_initial['power_total_W']:.2f} W")
        other_sockets = {k: v for k, v in idle_initial.get('all_sockets', {}).items()
                         if k != args.target_socket}
        if other_sockets:
            for sock_idx, vals in other_sockets.items():
                pkg = vals.get('energy_pkg_J', 0)
                ram = vals.get('energy_ram_J', 0)
                dur = idle_initial['duration_s']
                print(f"  [diag] Socket {sock_idx}: pkg={pkg/dur:.2f}W ram={ram/dur:.2f}W "
                      f"(not used in E_inf calc)")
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
        "platform": "linux_serdelek",
        "socket_cores": args.socket_cores,
        "target_socket": args.target_socket,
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
                        socket_cores=args.socket_cores,
                        target_socket=args.target_socket,
                        is_warmup=True,
                    )
                    result["run_id"] = run_id
                    result["run_index"] = run_i + 1
                    result = compute_energy(result, idle_initial)
                    fout.write(json.dumps(result) + "\n")
                    fout.flush()
                    if result["status"] == "OK":
                        e = result["energy"]
                        print(f"  [WARMUP] load_pkg={e['load_power_pkg_W']:.2f}W "
                              f"dur={e['duration_s']:.2f}s (discarded)")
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
                        llama_bench=llama_bench,
                        socket_cores=args.socket_cores,
                        target_socket=args.target_socket,
                    )
                    result["run_id"] = run_id
                    result["run_index"] = run_i + 1
                    result = compute_energy(result, idle_initial)
                    fout.write(json.dumps(result) + "\n")
                    fout.flush()

                    if result["status"] == "OK":
                        e = result["energy"]
                        def _fmt(v, fmt=".2f"):
                            return format(v, fmt) if v is not None else "N/A"
                        print(f"  [OK] pkg={_fmt(e['load_power_pkg_W'])}W "
                              f"ram={_fmt(e['load_power_ram_W'])}W "
                              f"dur={_fmt(e['duration_s'])}s "
                              f"E_inf={_fmt(e['energy_inference_total_J'])}J "
                              f"(pkg={_fmt(e['energy_inference_pkg_J'])}J + "
                              f"ram={_fmt(e['energy_inference_ram_J'])}J)")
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
                duration_s=args.idle_duration_s,
                socket_cores=args.socket_cores,
                target_socket=args.target_socket,
            )
            drift_pkg = (100.0 * (idle_final['power_pkg_W'] - idle_initial['power_pkg_W']) /
                         idle_initial['power_pkg_W'])
            print(f"  Final pkg power: {idle_final['power_pkg_W']:.2f}W (drift {drift_pkg:+.2f}%)")
            print(f"  Final ram power: {idle_final['power_ram_W']:.2f}W")
            meta["idle_final"] = idle_final
            meta["idle_drift_pkg_pct"] = drift_pkg
        except Exception as e:
            print(f"WARNING: final idle failed: {e}")

    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)

    print()
    print("=" * 60)
    print(f"SUMMARY: OK={n_ok} ERR={n_err} warmup={n_warmup}")
    print(f"Idle baseline S{args.target_socket} pkg: {idle_initial['power_pkg_W']:.2f}W")
    print(f"Idle baseline S{args.target_socket} ram: {idle_initial['power_ram_W']:.2f}W")
    print(f"Results: {results_path}")
    print(f"Meta:    {meta_path}")
    print("=" * 60)
    return 0 if n_err == 0 else 2

if __name__ == "__main__":
    sys.exit(main())
