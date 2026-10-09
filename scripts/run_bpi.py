#!/usr/bin/env python3
from __future__ import annotations
import argparse
import json
import statistics
import subprocess
import sys
import threading
import time
import urllib.request
import urllib.error
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_LLAMA_BENCH = PROJECT_ROOT / "llama.cpp" / "build" / "bin" / "llama-bench"
DEFAULT_MODELS_DIR = PROJECT_ROOT / "models"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "raw"

DEFAULT_TASKSET = None

def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()

class ShellyBackend:

    def __init__(self, ip: str, port: int = 80, switch_id: int = 0):
        self.ip = ip
        self.port = port
        self.switch_id = switch_id
        self.base_url = f"http://{ip}:{port}/rpc"
        self._stop = threading.Event()
        self._samples = []
        self._poll_thread = None

    def _rpc_call(self, method: str, params: dict = None, timeout: float = 5.0) -> dict:
        payload = {"id": 1, "method": method}
        if params:
            payload["params"] = params
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            self.base_url,
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read())

    def get_status(self) -> dict:
        return self._rpc_call("Switch.GetStatus", {"id": self.switch_id})

    def get_device_info(self) -> dict:
        return self._rpc_call("Shelly.GetDeviceInfo")

    def verify_connectivity(self) -> dict:
        try:
            info = self.get_device_info()
            return info.get("result", {})
        except Exception as e:
            raise RuntimeError(f"Cannot reach Shelly at {self.ip}: {e}")

    def _poll_loop(self, interval_s: float):
        while not self._stop.is_set():
            try:
                status = self.get_status()
                result = status.get("result", {})
                t = time.time()
                power = result.get("apower")
                voltage = result.get("voltage")
                current = result.get("current")
                if power is not None:
                    self._samples.append((t, power, voltage, current))
            except Exception as e:
                print(f"  [Shelly poll error] {e}", file=sys.stderr)

            self._stop.wait(timeout=interval_s)

    def start_polling(self, interval_s: float = 1.0):
        self._samples = []
        self._stop.clear()
        self._poll_thread = threading.Thread(
            target=self._poll_loop, args=(interval_s,), daemon=True
        )
        self._poll_thread.start()

    def stop_polling(self) -> dict:
        self._stop.set()
        if self._poll_thread:
            self._poll_thread.join(timeout=5.0)
        return self._aggregate_samples()

    def _aggregate_samples(self) -> dict:
        if not self._samples:
            return {
                "duration_s": 0,
                "mean_power_W": None,
                "median_power_W": None,
                "min_power_W": None,
                "max_power_W": None,
                "n_samples": 0,
                "energy_J": None,
                "samples": [],
            }

        times = [s[0] for s in self._samples]
        powers = [s[1] for s in self._samples]

        energy_J = 0.0
        for i in range(1, len(times)):
            dt = times[i] - times[i-1]
            avg_p = (powers[i] + powers[i-1]) / 2.0
            energy_J += avg_p * dt

        return {
            "duration_s": times[-1] - times[0] if len(times) > 1 else 0,
            "mean_power_W": statistics.mean(powers),
            "median_power_W": statistics.median(powers),
            "min_power_W": min(powers),
            "max_power_W": max(powers),
            "stddev_power_W": statistics.stdev(powers) if len(powers) > 1 else 0,
            "n_samples": len(powers),
            "energy_J": energy_J,
            "samples": [{"t": t, "p": p, "v": v, "i": i}
                        for t, p, v, i in self._samples],
        }

class MockBackend:

    def __init__(self, idle_W: float = 4.5, load_W: float = 8.5):
        self.idle_W = idle_W
        self.load_W = load_W
        self._start_time = None
        self._samples = []
        self._is_load = False

    def verify_connectivity(self) -> dict:
        return {
            "id": "mock", "model": "Mock Shelly Plug S MTR Gen3 Simulator",
            "fw_version": "mock-1.0", "name": "BPI-F3 Mock Backend"
        }

    def set_load_mode(self, is_load: bool):
        self._is_load = is_load

    def start_polling(self, interval_s: float = 1.0):
        self._samples = []
        self._start_time = time.time()

    def stop_polling(self) -> dict:
        if self._start_time is None:
            return {
                "duration_s": 0, "mean_power_W": 0, "energy_J": 0,
                "n_samples": 0, "samples": []
            }

        end = time.time()
        duration = end - self._start_time
        power = self.load_W if self._is_load else self.idle_W
        import random
        jitter_pct = 0.05

        n_samples = max(1, int(duration))
        samples = []
        for i in range(n_samples):
            t = self._start_time + i
            p = power * (1 + random.uniform(-jitter_pct, jitter_pct))
            samples.append((t, p, 230.0, p / 230.0))

        powers = [s[1] for s in samples]
        return {
            "duration_s": duration,
            "mean_power_W": statistics.mean(powers),
            "median_power_W": statistics.median(powers),
            "min_power_W": min(powers),
            "max_power_W": max(powers),
            "stddev_power_W": statistics.stdev(powers) if len(powers) > 1 else 0,
            "n_samples": len(powers),
            "energy_J": statistics.mean(powers) * duration,
            "samples": [{"t": t, "p": p, "v": v, "i": i}
                        for t, p, v, i in samples],
        }

def measure_idle_baseline(backend, duration_s: float = 60.0) -> dict:
    print(f"  [+] Measuring idle baseline ({duration_s}s)...")

    if isinstance(backend, MockBackend):
        backend.set_load_mode(False)

    backend.start_polling(interval_s=1.0)

    t_start = time.time()
    try:
        time.sleep(duration_s)
    except KeyboardInterrupt:
        pass
    t_end = time.time()

    stats = backend.stop_polling()
    stats["timestamp_iso"] = now_iso()
    stats["target_duration_s"] = duration_s
    stats["wall_duration_s"] = t_end - t_start
    return stats

def run_llama_bench(
    llama_bench: Path,
    model: Path,
    n_prompt: int,
    n_gen: int,
    threads: int,
    reps: int,
    backend,
    timeout: float = 3600,
) -> dict:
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

    if isinstance(backend, MockBackend):
        backend.set_load_mode(True)

    backend.start_polling(interval_s=1.0)
    t_start = time.time()

    try:
        result = subprocess.run(
            cmd, capture_output=True, text=True, timeout=timeout
        )
    except subprocess.TimeoutExpired:
        backend.stop_polling()
        raise RuntimeError(f"llama-bench timeout after {timeout}s")

    t_end = time.time()
    stats = backend.stop_polling()

    if result.returncode != 0:
        raise RuntimeError(
            f"llama-bench failed (code {result.returncode}):\n"
            f"stderr: {result.stderr[:1500]}"
        )

    out = result.stdout
    json_start = out.find("[")
    if json_start < 0:
        raise RuntimeError(f"No JSON in llama-bench output: {out[:500]}")
    bench_results = json.loads(out[json_start:])

    return {
        "bench_results": bench_results,
        "backend_stats": stats,
        "wall_time_s": t_end - t_start,
        "t_start_unix": t_start,
        "t_end_unix": t_end,
        "stdout": result.stdout,
        "stderr": result.stderr[:2000],
        "cmd": " ".join(cmd),
    }

def measure_load(
    config: dict,
    model_path: Path,
    llama_bench: Path,
    backend,
    is_warmup: bool = False,
) -> dict:
    print(f"  [+] Running llama-bench under {type(backend).__name__}...")

    try:
        wrapped = run_llama_bench(
            llama_bench=llama_bench, model=model_path,
            n_prompt=config["n_prompt"], n_gen=config["n_gen"],
            threads=config["threads"], reps=config["reps"],
            backend=backend,
        )
    except Exception as e:
        return {
            "config": config, "model_path": str(model_path),
            "status": "ERROR",
            "error": f"{type(e).__name__}: {e}",
            "is_warmup": is_warmup,
        }

    backend_stats = wrapped["backend_stats"]

    return {
        "timestamp_iso": now_iso(),
        "config": config,
        "model_path": str(model_path),
        "status": "OK",
        "is_warmup": is_warmup,
        "bench_results": wrapped["bench_results"],
        "load": {
            "duration_s": backend_stats["duration_s"],
            "wall_time_s": wrapped["wall_time_s"],
            "mean_power_W": backend_stats["mean_power_W"],
            "median_power_W": backend_stats["median_power_W"],
            "min_power_W": backend_stats["min_power_W"],
            "max_power_W": backend_stats["max_power_W"],
            "stddev_power_W": backend_stats["stddev_power_W"],
            "n_samples": backend_stats["n_samples"],
            "energy_J": backend_stats["energy_J"],
        },
        "raw_samples": backend_stats["samples"],
    }

def compute_energy(load_result: dict, idle_baseline: dict) -> dict:
    if load_result["status"] != "OK":
        return load_result

    load = load_result["load"]
    duration = load["duration_s"]
    P_load = load["mean_power_W"]
    P_idle = idle_baseline["mean_power_W"]

    if P_load is not None and P_idle is not None and duration is not None:
        e_inf = (P_load - P_idle) * duration
    else:
        e_inf = None

    load_result["energy"] = {
        "idle_power_W": P_idle,
        "load_power_W": P_load,
        "duration_s": duration,
        "energy_total_J": load["energy_J"],
        "energy_inference_J": e_inf,
    }
    return load_result

def iter_configs(sweep_config: dict):
    models_dir = Path(sweep_config.get("models_dir", DEFAULT_MODELS_DIR))
    if not models_dir.is_absolute():
        models_dir = PROJECT_ROOT / models_dir
    base = {
        "n_prompt": sweep_config.get("n_prompt", 512),
        "n_gen": sweep_config.get("n_gen", 128),
        "reps": sweep_config.get("reps", 3),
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
    ap = argparse.ArgumentParser(description="BPI-F3 (RISC-V SpacemiT K1) measurement runner using Shelly Plug S MTR Gen3.")
    ap.add_argument("--config", required=True)
    ap.add_argument("--backend", choices=["shelly", "mock"], default="shelly",
                    help="Power measurement backend (default: shelly)")
    ap.add_argument("--shelly-ip", default=None,
                    help="Shelly Plug S IP address (required for --backend=shelly)")
    ap.add_argument("--shelly-port", type=int, default=80)
    ap.add_argument("--llama-bench", default=str(DEFAULT_LLAMA_BENCH))
    ap.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--runs", type=int, default=1)
    ap.add_argument("--idle-duration-s", type=float, default=60.0)
    ap.add_argument("--final-idle", action="store_true")
    ap.add_argument("--mock-idle-W", type=float, default=4.5,
                    help="Mock backend idle power (default: 4.5 W)")
    ap.add_argument("--mock-load-W", type=float, default=8.5,
                    help="Mock backend load power (default: 8.5 W)")
    args = ap.parse_args()

    if args.backend == "shelly":
        if not args.shelly_ip:
            print("ERROR: --shelly-ip required for --backend=shelly", file=sys.stderr)
            return 1
        backend = ShellyBackend(ip=args.shelly_ip, port=args.shelly_port)
        try:
            info = backend.verify_connectivity()
            print(f"Shelly connected: {info.get('id', '?')} "
                  f"(fw {info.get('fw_version', '?')}, "
                  f"model {info.get('model', '?')})")
        except Exception as e:
            print(f"ERROR: {e}", file=sys.stderr)
            return 1
    else:
        backend = MockBackend(idle_W=args.mock_idle_W, load_W=args.mock_load_W)
        print(f"Mock backend: idle={args.mock_idle_W}W, load={args.mock_load_W}W")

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
    print(f"  Backend: {args.backend}")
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
    results_path = output_dir / f"bpi_results_{ts_tag}.jsonl"
    meta_path = output_dir / f"bpi_meta_{ts_tag}.json"
    print(f"Results: {results_path}")
    print(f"Meta:    {meta_path}")
    print()

    print("=" * 60)
    print("PHASE 1: Initial idle baseline")
    print("=" * 60)
    try:
        idle_initial = measure_idle_baseline(backend, args.idle_duration_s)
        print(f"  Mean power: {idle_initial['mean_power_W']:.2f} W")
        print(f"  Median:     {idle_initial['median_power_W']:.2f} W")
        print(f"  Std:        {idle_initial['stddev_power_W']:.2f} W")
        print(f"  Samples:    {idle_initial['n_samples']}")
        print(f"  Energy:     {idle_initial['energy_J']:.2f} J ({idle_initial['duration_s']:.2f}s)")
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
        "platform": "bpi_f3_k1",
        "backend": args.backend,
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
                        config=warmup_cfg, model_path=warmup_path,
                        llama_bench=llama_bench, backend=backend, is_warmup=True,
                    )
                    result["run_id"] = run_id
                    result["run_index"] = run_i + 1
                    result = compute_energy(result, idle_initial)
                    fout.write(json.dumps(result) + "\n")
                    fout.flush()
                    if result["status"] == "OK":
                        e = result["energy"]
                        print(f"  [WARMUP] load={e['load_power_W']:.2f}W "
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
                        llama_bench=llama_bench, backend=backend,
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
                        print(f"  [OK] load={_fmt(e['load_power_W'])}W "
                              f"dur={_fmt(e['duration_s'])}s "
                              f"E_total={_fmt(e['energy_total_J'])}J "
                              f"E_inf={_fmt(e['energy_inference_J'])}J")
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
            idle_final = measure_idle_baseline(backend, args.idle_duration_s)
            drift = (100.0 * (idle_final['mean_power_W'] - idle_initial['mean_power_W'])
                     / idle_initial['mean_power_W'])
            print(f"  Final power: {idle_final['mean_power_W']:.2f}W (drift {drift:+.2f}%)")
            meta["idle_final"] = idle_final
            meta["idle_drift_pct"] = drift
        except Exception as e:
            print(f"WARNING: final idle failed: {e}")

    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)

    print()
    print("=" * 60)
    print(f"SUMMARY: OK={n_ok} ERR={n_err} warmup={n_warmup}")
    print(f"Idle baseline: {idle_initial['mean_power_W']:.2f}W")
    print(f"Results: {results_path}")
    print(f"Meta:    {meta_path}")
    print("=" * 60)
    return 0 if n_err == 0 else 2

if __name__ == "__main__":
    sys.exit(main())
