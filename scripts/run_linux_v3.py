#!/usr/bin/env python3
from __future__ import annotations
import argparse
import glob
import json
import os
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

RAPL_EVENTS = ("power/energy-pkg/", "power/energy-ram/")
SYSFS_PMU = "/sys/bus/event_source/devices"
CAS_BYTES = 64

def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()

def _read_first_int(path: str):
    try:
        with open(path) as f:
            txt = f.read().strip()
    except OSError:
        return None
    m = re.search(r"\d+", txt)
    return int(m.group(0)) if m else None

def _cpu_socket(cpu: int):
    return _read_first_int(
        f"/sys/devices/system/cpu/cpu{cpu}/topology/physical_package_id"
    )

def discover_imc_pmus() -> list[dict]:
    pmus = []
    for path in sorted(glob.glob(os.path.join(SYSFS_PMU, "uncore_imc*"))):
        pmu = os.path.basename(path)
        cpu = _read_first_int(os.path.join(path, "cpumask"))
        socket = _cpu_socket(cpu) if cpu is not None else None
        events = set()
        ev_dir = os.path.join(path, "events")
        if os.path.isdir(ev_dir):
            for ev in os.listdir(ev_dir):
                if ev in ("cas_count_read", "cas_count_write",
                          "data_read", "data_write"):
                    events.add(ev)
        pmus.append({"pmu": pmu, "socket": socket, "cpu": cpu, "events": events})
    return pmus

def select_imc_events(pmus: list[dict], target_socket: int):
    on_socket = [p for p in pmus if p["socket"] == target_socket]
    cas_pmus = [p for p in on_socket
                if {"cas_count_read", "cas_count_write"} <= p["events"]]
    data_pmus = [p for p in on_socket
                 if {"data_read", "data_write"} <= p["events"]
                 and "free_running" in p["pmu"]]

    if cas_pmus:
        read_ev, write_ev, family, chosen = (
            "cas_count_read", "cas_count_write", "cas", cas_pmus
        )
    elif data_pmus:
        read_ev, write_ev, family, chosen = (
            "data_read", "data_write", "data", data_pmus
        )
    else:
        return [], [], None

    specs = []
    for p in chosen:
        specs.append(f"{p['pmu']}/{read_ev}/")
        specs.append(f"{p['pmu']}/{write_ev}/")
    return specs, [p["pmu"] for p in chosen], family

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

def _unit_to_bytes(value: float, unit: str | None) -> float:
    if unit is None:
        return value * CAS_BYTES
    u = unit.lower()
    if u in ("mib",):
        return value * 1024 * 1024
    if u in ("mb",):
        return value * 1000 * 1000
    if u in ("kib",):
        return value * 1024
    if u in ("kb",):
        return value * 1000
    if u in ("gib",):
        return value * 1024 ** 3
    if u in ("gb",):
        return value * 1000 ** 3
    if u in ("b", "byte", "bytes", "count"):
        return value
    return value * CAS_BYTES

_RAPL_EVENT_RE = re.compile(r"power/energy-(pkg|ram|cores)/\s*$")
_IMC_EVENT_RE = re.compile(
    r"(uncore_imc\S*?)/(cas_count_read|cas_count_write|data_read|data_write)/\s*$"
)
_SOCKET_RE = re.compile(r"^S(\d+)\b")
_UNIT_TAIL_RE = re.compile(r"\s+([A-Za-z]+)$")
_HEAD_RE = re.compile(r"^S\d+\s+\d+\s+(.*)$")
_TIME_RE = re.compile(r"([\d.,\s]+?)\s+seconds\s+time\s+elapsed")

def _split_value_unit(head_no_event: str):
    head = head_no_event.rstrip()
    unit = None
    m_unit = _UNIT_TAIL_RE.search(head)
    if m_unit:
        unit = m_unit.group(1)
        head = head[:m_unit.start()].rstrip()
    m_head = _HEAD_RE.match(head)
    value_str = m_head.group(1) if m_head else head
    return _normalize_number(value_str), unit

def parse_perf_stat_output(output: str, target_socket: int = 0) -> dict:
    result = {
        "energy_pkg_J": None,
        "energy_ram_J": None,
        "energy_cores_J": None,
        "duration_s": None,
        "target_socket": target_socket,
        "raw_output": output,
        "all_sockets": {},
        "imc_by_socket": {},
    }

    rapl_socket_pattern = re.compile(
        r"^S(\d+)\s+\d+\s+([\d.,\s]+?)\s+Joules?\s+power/energy-(pkg|ram|cores)/"
    )
    rapl_fallback_pattern = re.compile(
        r"^\s*([\d.,\s]+?)\s+Joules?\s+power/energy-(pkg|ram|cores)/"
    )

    for raw_line in output.splitlines():
        line = raw_line.strip()

        m_imc = _IMC_EVENT_RE.search(line)
        if m_imc:
            m_sock = _SOCKET_RE.match(line)
            if m_sock:
                sock = int(m_sock.group(1))
                value, unit = _split_value_unit(line[:m_imc.start()])
                ev = m_imc.group(2)
                key = "read_bytes" if ev in ("cas_count_read", "data_read") \
                    else "write_bytes"
                bucket = result["imc_by_socket"].setdefault(
                    sock, {"read_bytes": 0.0, "write_bytes": 0.0}
                )
                bucket[key] += _unit_to_bytes(value, unit)
            continue

        m = rapl_socket_pattern.match(line)
        if m:
            sock_idx = int(m.group(1))
            val = _normalize_number(m.group(2))
            domain = m.group(3)
            result["all_sockets"].setdefault(sock_idx, {})[f"energy_{domain}_J"] = val
            if sock_idx == target_socket:
                result[f"energy_{domain}_J"] = val
            continue

        tm = _TIME_RE.search(line)
        if tm:
            result["duration_s"] = _normalize_number(tm.group(1))
            continue

        if "Joules" in line:
            fm = rapl_fallback_pattern.match(line)
            if fm:
                val = _normalize_number(fm.group(1))
                domain = fm.group(2)
                if result.get(f"energy_{domain}_J") is None:
                    result[f"energy_{domain}_J"] = val

    tgt = result["imc_by_socket"].get(
        target_socket, {"read_bytes": 0.0, "write_bytes": 0.0}
    )
    all_read = sum(v["read_bytes"] for v in result["imc_by_socket"].values())
    all_write = sum(v["write_bytes"] for v in result["imc_by_socket"].values())
    result["imc_read_bytes"] = tgt["read_bytes"] or None
    result["imc_write_bytes"] = tgt["write_bytes"] or None
    result["imc_total_bytes"] = (
        (tgt["read_bytes"] + tgt["write_bytes"])
        if (tgt["read_bytes"] or tgt["write_bytes"]) else None
    )
    result["imc_total_bytes_all_sockets"] = (
        (all_read + all_write) if (all_read or all_write) else None
    )
    return result

def _bandwidth_block(read_b, write_b, duration_s, ceiling_gbps):
    if duration_s is None or not duration_s:
        return None
    out = {
        "read_gbps": (read_b / 1e9 / duration_s) if read_b else None,
        "write_gbps": (write_b / 1e9 / duration_s) if write_b else None,
        "total_gbps": (
            ((read_b or 0) + (write_b or 0)) / 1e9 / duration_s
            if (read_b or write_b) else None
        ),
        "read_bytes": read_b,
        "write_bytes": write_b,
        "duration_s": duration_s,
    }
    if ceiling_gbps and out["total_gbps"] is not None:
        out["ceiling_gbps"] = ceiling_gbps
        out["utilisation_pct"] = 100.0 * out["total_gbps"] / ceiling_gbps
    return out

def run_perf_command(
    cmd_args: list[str],
    socket_cores: str = DEFAULT_SOCKET_CORES,
    target_socket: int = DEFAULT_TARGET_SOCKET,
    perf_events: tuple = RAPL_EVENTS,
    imc_events: list[str] | None = None,
    timeout: float = 900,
) -> dict:
    all_events = list(perf_events) + list(imc_events or [])
    events_str = ",".join(all_events)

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
        full_cmd, capture_output=True, text=True, timeout=timeout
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
    perf_events: tuple = RAPL_EVENTS,
    imc_events: list[str] | None = None,
    ceiling_gbps: float | None = None,
) -> dict:
    print(f"  [+] Measuring idle baseline ({duration_s}s, socket {target_socket})...")
    perf_result = run_perf_command(
        cmd_args=["sleep", str(duration_s)],
        socket_cores=socket_cores,
        target_socket=target_socket,
        perf_events=perf_events,
        imc_events=imc_events,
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
        "bandwidth": _bandwidth_block(
            perf_result.get("imc_read_bytes"),
            perf_result.get("imc_write_bytes"),
            actual_duration, ceiling_gbps,
        ),
        "all_sockets": perf_result.get("all_sockets", {}),
        "imc_by_socket": perf_result.get("imc_by_socket", {}),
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
    imc_events: list[str] | None = None,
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
        imc_events=imc_events,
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
    return {"bench_results": bench_results, "perf_result": perf_result}

def measure_load(
    config: dict,
    model_path: Path,
    llama_bench: Path,
    socket_cores: str,
    target_socket: int,
    imc_events: list[str] | None = None,
    ceiling_gbps: float | None = None,
    is_warmup: bool = False,
) -> dict:
    print(f"  [+] Running llama-bench under perf (taskset {socket_cores}, S{target_socket})...")
    try:
        wrapped = run_llama_bench(
            llama_bench=llama_bench, model=model_path,
            n_prompt=config["n_prompt"], n_gen=config["n_gen"],
            threads=config["threads"], reps=config["reps"],
            socket_cores=socket_cores, target_socket=target_socket,
            imc_events=imc_events,
        )
    except Exception as e:
        return {
            "config": config, "model_path": str(model_path),
            "status": "ERROR", "error": f"{type(e).__name__}: {e}",
            "is_warmup": is_warmup,
        }

    perf = wrapped["perf_result"]
    bench = wrapped["bench_results"]
    duration = perf["duration_s"]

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
            "duration_s": duration,
            "wall_time_s": perf["wall_time_s"],
            "energy_pkg_J": perf["energy_pkg_J"],
            "energy_ram_J": perf["energy_ram_J"],
            "energy_total_J": ((perf["energy_pkg_J"] or 0) + (perf["energy_ram_J"] or 0)),
            "power_pkg_W": (
                perf["energy_pkg_J"] / duration
                if perf["energy_pkg_J"] and duration else None
            ),
            "power_ram_W": (
                perf["energy_ram_J"] / duration
                if perf["energy_ram_J"] and duration else None
            ),
            "power_total_W": (
                ((perf["energy_pkg_J"] or 0) + (perf["energy_ram_J"] or 0)) / duration
                if duration else None
            ),
            "bandwidth": _bandwidth_block(
                perf.get("imc_read_bytes"), perf.get("imc_write_bytes"),
                duration, ceiling_gbps,
            ),
            "all_sockets": perf.get("all_sockets", {}),
            "imc_by_socket": perf.get("imc_by_socket", {}),
            "imc_total_bytes_all_sockets": perf.get("imc_total_bytes_all_sockets"),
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

    lb = load.get("bandwidth")
    ib = idle_baseline.get("bandwidth")
    if lb and lb.get("total_gbps") is not None:
        net = {
            "load_total_gbps": lb.get("total_gbps"),
            "idle_total_gbps": ib.get("total_gbps") if ib else None,
        }
        if ib and ib.get("total_gbps") is not None:
            net["net_total_gbps"] = lb["total_gbps"] - ib["total_gbps"]
        if lb.get("utilisation_pct") is not None:
            net["load_utilisation_pct"] = lb["utilisation_pct"]
        load_result["bandwidth"] = net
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

def do_probe(target_socket: int, imc_events_override: list[str] | None):
    print("=" * 64)
    print("IMC PROBE")
    print("=" * 64)
    if not perf_available():
        print("  perf or RAPL power events NOT available.")
    else:
        print("  perf + RAPL power events: OK")

    pmus = discover_imc_pmus()
    if not pmus:
        print("  No uncore_imc* PMUs found under", SYSFS_PMU)
        print("  Cross-check: perf list | grep -i imc")
        print("  Without IMC counters this script can still run RAPL-only")
        print("  (pass --allow-no-imc), but bandwidth columns will be empty.")
        return

    by_socket: dict[int, list[dict]] = {}
    for p in pmus:
        by_socket.setdefault(p["socket"], []).append(p)
    for sock in sorted(by_socket, key=lambda x: (x is None, x)):
        print(f"\n  Socket {sock}:")
        for p in by_socket[sock]:
            evs = ",".join(sorted(p["events"])) or "(none)"
            print(f"    {p['pmu']:<28} cpu={p['cpu']} events=[{evs}]")

    specs, used, family = select_imc_events(pmus, target_socket)
    print(f"\n  Target socket S{target_socket}: family={family}, "
          f"PMUs used={used}")
    if imc_events_override:
        print(f"  (override supplied; will use --imc-events instead)")
        specs = imc_events_override
    if specs:
        print("\n  Suggested perf -e fragment for bandwidth:")
        print("    " + ",".join(RAPL_EVENTS) + "," + ",".join(specs))
    else:
        print("\n  No usable CAS/data events on the target socket.")
    print("\n  Ceiling reminder: Xeon Gold 6326 = 8x DDR4-3200 ~= 204.8 GB/s")
    print("  per socket AT FULL DIMM population. Confirm your R750 layout and")
    print("  pass --mem-bw-ceiling-gbps with the real ceiling.")
    print("=" * 64)

def main() -> int:
    ap = argparse.ArgumentParser(description="Linux (serdelek) measurement runner: perf RAPL energy + uncore IMC memory bandwidth.")
    ap.add_argument("--config")
    ap.add_argument("--llama-bench", default=str(DEFAULT_LLAMA_BENCH))
    ap.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    ap.add_argument("--socket-cores", default=DEFAULT_SOCKET_CORES,
                    help=f"taskset -c (default {DEFAULT_SOCKET_CORES} = socket 0 physical, no HT)")
    ap.add_argument("--target-socket", type=int, default=DEFAULT_TARGET_SOCKET)
    ap.add_argument("--probe", action="store_true",
                    help="discover IMC PMUs + suggested -e string, then exit")
    ap.add_argument("--imc-events", default=None,
                    help="comma-separated perf -e IMC fragment to OVERRIDE auto-discovery, "
                         "e.g. 'uncore_imc_0/cas_count_read/,uncore_imc_0/cas_count_write/'")
    ap.add_argument("--mem-bw-ceiling-gbps", type=float, default=None,
                    help="memory bandwidth ceiling (GB/s) for the target socket; "
                         "enables utilisation %%")
    ap.add_argument("--allow-no-imc", action="store_true",
                    help="proceed RAPL-only if no IMC counters are found")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--runs", type=int, default=1)
    ap.add_argument("--idle-duration-s", type=float, default=60.0)
    ap.add_argument("--final-idle", action="store_true")
    args = ap.parse_args()

    imc_override = (
        [s for s in args.imc_events.split(",") if s.strip()]
        if args.imc_events else None
    )

    if args.probe:
        do_probe(args.target_socket, imc_override)
        return 0

    if not perf_available():
        print("ERROR: perf not available or RAPL events missing", file=sys.stderr)
        return 1

    if not args.config:
        print("ERROR: --config is required (or use --probe)", file=sys.stderr)
        return 1

    if imc_override is not None:
        imc_events = imc_override
        imc_family = "override"
        imc_pmus_used = "(override)"
    else:
        pmus = discover_imc_pmus()
        imc_events, imc_pmus_used, imc_family = select_imc_events(
            pmus, args.target_socket
        )

    if not imc_events:
        msg = ("No IMC bandwidth counters available for socket "
               f"S{args.target_socket}.")
        if args.allow_no_imc:
            print(f"WARNING: {msg} Proceeding RAPL-only; bandwidth will be empty.")
            imc_events = []
        else:
            print(f"ERROR: {msg}", file=sys.stderr)
            print("Run with --probe to inspect, supply --imc-events, "
                  "or pass --allow-no-imc.", file=sys.stderr)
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

    print("Sweep plan:")
    print(f"  Configurations: {len(configs)}")
    print(f"  Runs: {args.runs}")
    print(f"  Total: {len(configs) * args.runs} (+ {args.runs} warmups)")
    print(f"  Socket cores (taskset): {args.socket_cores}")
    print(f"  Target socket (RAPL+IMC): S{args.target_socket}")
    print(f"  IMC family: {imc_family}, PMUs: {imc_pmus_used}")
    print(f"  IMC events: {imc_events if imc_events else '(none, RAPL-only)'}")
    print(f"  BW ceiling: "
          f"{args.mem_bw_ceiling_gbps if args.mem_bw_ceiling_gbps else 'unset (no util%)'}")
    print(f"  Idle baseline: {args.idle_duration_s}s")
    print()

    if args.dry_run:
        for run_i in range(args.runs):
            print(f"--- Run {run_i+1}/{args.runs} ---")
            for i, (cfg, mp) in enumerate(configs, 1):
                tag = "" if mp.exists() else "  *MISSING*"
                print(f"  [{i}/{len(configs)}] {cfg['model_name']} {cfg['quantization']} "
                      f"t={cfg['threads']} p={cfg['n_prompt']} g={cfg['n_gen']}{tag}")
        return 0

    ts_tag = datetime.now().strftime("%Y%m%d-%H%M%S")
    results_path = output_dir / f"linux_bw_results_{ts_tag}.jsonl"
    meta_path = output_dir / f"linux_bw_meta_{ts_tag}.json"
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
            imc_events=imc_events,
            ceiling_gbps=args.mem_bw_ceiling_gbps,
        )
        print(f"  S{args.target_socket} pkg: {idle_initial['power_pkg_W']:.2f} W, "
              f"ram: {idle_initial['power_ram_W']:.2f} W")
        ib = idle_initial.get("bandwidth")
        if ib and ib.get("total_gbps") is not None:
            print(f"  S{args.target_socket} idle BW: {ib['total_gbps']:.2f} GB/s "
                  f"(r={ib.get('read_gbps') or 0:.2f} w={ib.get('write_gbps') or 0:.2f})")
    except Exception as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1

    meta = {
        "ts_tag": ts_tag,
        "config_path": str(config_path),
        "sweep_config": sweep_config,
        "args": vars(args),
        "imc_events": imc_events,
        "imc_family": imc_family,
        "imc_pmus_used": imc_pmus_used,
        "mem_bw_ceiling_gbps": args.mem_bw_ceiling_gbps,
        "idle_initial": idle_initial,
        "idle_final": None,
        "platform": "linux_serdelek",
        "socket_cores": args.socket_cores,
        "target_socket": args.target_socket,
    }

    n_ok = n_err = n_warmup = 0
    with open(results_path, "w") as fout:
        for run_i in range(args.runs):
            print()
            print("=" * 60)
            print(f"PHASE 2: Sweep run {run_i+1}/{args.runs}")
            print("=" * 60)

            if warmup_cfg and warmup_path and warmup_path.exists():
                print(f"[warmup] {warmup_cfg['model_name']} {warmup_cfg['quantization']} "
                      f"t={warmup_cfg['threads']}")
                try:
                    result = measure_load(
                        config=warmup_cfg, model_path=warmup_path,
                        llama_bench=llama_bench, socket_cores=args.socket_cores,
                        target_socket=args.target_socket, imc_events=imc_events,
                        ceiling_gbps=args.mem_bw_ceiling_gbps, is_warmup=True,
                    )
                    result["run_id"] = f"{ts_tag}_r{run_i+1}_warmup"
                    result["run_index"] = run_i + 1
                    result = compute_energy(result, idle_initial)
                    fout.write(json.dumps(result) + "\n"); fout.flush()
                    if result["status"] == "OK":
                        n_warmup += 1
                        print("  [WARMUP] discarded")
                except Exception as e:
                    print(f"  [WARMUP EXCEPTION] {type(e).__name__}: {e}")

            for i, (cfg, model_path) in enumerate(configs, 1):
                run_id = f"{ts_tag}_r{run_i+1}_{i:03d}"
                print(f"[{i}/{len(configs)}] r{run_i+1} {cfg['model_name']} "
                      f"{cfg['quantization']} t={cfg['threads']} "
                      f"p={cfg['n_prompt']} g={cfg['n_gen']}")

                if not model_path.exists():
                    print("  [!] SKIP - model missing")
                    fout.write(json.dumps({
                        "run_id": run_id, "run_index": run_i + 1,
                        "config": cfg, "model_path": str(model_path),
                        "status": "SKIP", "error": "Model not found",
                    }) + "\n"); fout.flush()
                    n_err += 1
                    continue

                try:
                    result = measure_load(
                        config=cfg, model_path=model_path,
                        llama_bench=llama_bench, socket_cores=args.socket_cores,
                        target_socket=args.target_socket, imc_events=imc_events,
                        ceiling_gbps=args.mem_bw_ceiling_gbps,
                    )
                    result["run_id"] = run_id
                    result["run_index"] = run_i + 1
                    result = compute_energy(result, idle_initial)
                    fout.write(json.dumps(result) + "\n"); fout.flush()

                    if result["status"] == "OK":
                        e = result["energy"]
                        bw = result.get("bandwidth", {})
                        def _fmt(v, f=".2f"):
                            return format(v, f) if v is not None else "N/A"
                        bw_str = ""
                        if bw.get("load_total_gbps") is not None:
                            bw_str = (f" BW={_fmt(bw['load_total_gbps'])}GB/s")
                            if bw.get("load_utilisation_pct") is not None:
                                bw_str += f" ({_fmt(bw['load_utilisation_pct'],'.1f')}%)"
                        print(f"  [OK] pkg={_fmt(e['load_power_pkg_W'])}W "
                              f"dur={_fmt(e['duration_s'])}s "
                              f"E_inf={_fmt(e['energy_inference_total_J'])}J{bw_str}")
                        n_ok += 1
                    else:
                        print(f"  [ERR] {result.get('error', '?')}")
                        n_err += 1
                except KeyboardInterrupt:
                    print("\nInterrupted"); break
                except Exception as e:
                    print(f"  [EXCEPTION] {type(e).__name__}: {e}")
                    fout.write(json.dumps({
                        "run_id": run_id, "run_index": run_i + 1,
                        "config": cfg, "model_path": str(model_path),
                        "status": "EXCEPTION", "error": f"{type(e).__name__}: {e}",
                    }) + "\n"); fout.flush()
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
                imc_events=imc_events,
                ceiling_gbps=args.mem_bw_ceiling_gbps,
            )
            drift_pkg = (100.0 * (idle_final['power_pkg_W'] - idle_initial['power_pkg_W']) /
                         idle_initial['power_pkg_W'])
            print(f"  Final pkg power: {idle_final['power_pkg_W']:.2f}W (drift {drift_pkg:+.2f}%)")
            meta["idle_final"] = idle_final
            meta["idle_drift_pkg_pct"] = drift_pkg
        except Exception as e:
            print(f"WARNING: final idle failed: {e}")

    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)

    print()
    print("=" * 60)
    print(f"SUMMARY: OK={n_ok} ERR={n_err} warmup={n_warmup}")
    print(f"Results: {results_path}")
    print(f"Meta:    {meta_path}")
    print("=" * 60)
    return 0 if n_err == 0 else 2

if __name__ == "__main__":
    sys.exit(main())
