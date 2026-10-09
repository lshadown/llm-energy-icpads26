#!/usr/bin/env python3
from __future__ import annotations
import argparse
import os
import re
import signal
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_LOG_DIR = PROJECT_ROOT / "data" / "raw"

SYSTEM_USERS = {
    "root", "daemon", "bin", "sys", "sync", "games", "man", "lp",
    "mail", "news", "uucp", "proxy", "www-data", "backup", "list",
    "irc", "gnats", "nobody", "systemd-network", "systemd-resolve",
    "systemd-timesync", "messagebus", "syslog", "sshd", "pollinate",
    "uuidd", "tcpdump", "tss", "landscape", "fwupd-refresh",
    "ntp", "chrony", "postfix", "postgres", "mysql", "redis",
    "memcached", "lxd", "fwupd", "saned", "colord", "geoclue",
    "pulse", "kernoops", "avahi", "rtkit", "dnsmasq", "cups-pk-helper",
    "speech-dispatcher", "usbmux", "hplip", "snapd",
}

def is_system_user(username: str) -> bool:
    if username in SYSTEM_USERS:
        return True
    if username.startswith("_"):
        return True
    return False

def get_logged_in_users() -> list[dict]:
    try:
        result = subprocess.run(
            ["who"], capture_output=True, text=True, timeout=5
        )
        users = []
        for line in result.stdout.splitlines():
            parts = line.split()
            if len(parts) >= 1:
                users.append({
                    "user": parts[0],
                    "tty": parts[1] if len(parts) > 1 else "?",
                    "when": " ".join(parts[2:4]) if len(parts) > 3 else "?",
                    "from": parts[-1] if len(parts) > 4 and "(" in parts[-1] else "local",
                })
        return users
    except Exception:
        return []

def get_top_cpu_processes(n: int = 5, exclude_users: set = None) -> list[dict]:
    exclude_users = exclude_users or set()
    try:
        result = subprocess.run(
            ["ps", "aux", "--sort=-%cpu"],
            capture_output=True, text=True, timeout=5
        )
        procs = []
        lines = result.stdout.splitlines()[1:]
        for line in lines:
            parts = line.split(None, 10)
            if len(parts) < 11:
                continue
            try:
                user = parts[0]
                pid = parts[1]
                cpu = float(parts[2])
                cmd = parts[10][:60]
            except (ValueError, IndexError):
                continue

            if user in exclude_users:
                continue
            if cpu < 1.0:
                continue

            procs.append({
                "user": user,
                "pid": pid,
                "cpu_pct": cpu,
                "cmd": cmd,
            })
            if len(procs) >= n:
                break
        return procs
    except Exception:
        return []

def get_load_average() -> tuple[float, float, float]:
    try:
        with open("/proc/loadavg") as f:
            parts = f.read().split()
        return float(parts[0]), float(parts[1]), float(parts[2])
    except Exception:
        return (0.0, 0.0, 0.0)

def get_self_user() -> str:
    try:
        return os.getlogin()
    except OSError:
        return subprocess.run(
            ["whoami"], capture_output=True, text=True, timeout=2
        ).stdout.strip() or "unknown"

def check_contamination(
    self_user: str,
    cpu_threshold_pct: float = 25.0,
    load_threshold: float = 8.0,
    strict: bool = False,
) -> tuple[bool, list[str]]:
    warnings = []

    users = get_logged_in_users()
    other_users_raw = [u for u in users if u["user"] != self_user]

    if strict:
        other_users = other_users_raw
    else:
        other_users = [u for u in other_users_raw if not is_system_user(u["user"])]

    if other_users:
        names = sorted(set(u["user"] for u in other_users))
        warnings.append(f"Other HUMAN users logged in: {', '.join(names)}")

    exclude = {self_user}
    if not strict:
        exclude.update(SYSTEM_USERS)

    procs = get_top_cpu_processes(n=10, exclude_users=exclude)
    if not strict:
        procs = [p for p in procs if not p["user"].startswith("_")]

    suspicious = [p for p in procs if p["cpu_pct"] >= cpu_threshold_pct]
    if suspicious:
        warnings.append(
            f"High-CPU non-self processes: "
            + "; ".join(f"{p['user']}@{p['pid']}={p['cpu_pct']:.0f}%({p['cmd'][:30]})"
                        for p in suspicious[:3])
        )

    load_1m, load_5m, load_15m = get_load_average()
    if load_5m > load_threshold:
        warnings.append(f"Load 5m={load_5m:.1f} (threshold {load_threshold})")

    return (len(warnings) > 0, warnings)

def format_status(ts: str, contaminated: bool, warnings: list[str],
                  users: list[dict], load: tuple, top_procs: list[dict]) -> str:
    flag = "CONTAMINATED" if contaminated else "CLEAN"
    user_count = len(users)
    load_str = f"L1={load[0]:.1f} L5={load[1]:.1f} L15={load[2]:.1f}"

    line = f"[{ts}] [{flag}] users={user_count} {load_str}"
    if warnings:
        line += " | " + " | ".join(warnings)
    if top_procs:
        line += " | top3: " + ", ".join(
            f"{p['user']}={p['cpu_pct']:.0f}%" for p in top_procs[:3]
        )
    return line

def main() -> int:
    ap = argparse.ArgumentParser(description="Contamination monitor for serdelek measurements.")
    ap.add_argument("--interval", type=int, default=10,
                    help="Check interval in seconds (default: 10)")
    ap.add_argument("--output", default=None,
                    help="Output log file (default: auto-named in data/raw/)")
    ap.add_argument("--cpu-threshold", type=float, default=25.0,
                    help="Flag non-self processes above this CPU %% (default: 25)")
    ap.add_argument("--load-threshold", type=float, default=8.0,
                    help="Flag if 5min load average exceeds (default: 8)")
    ap.add_argument("--strict", action="store_true",
                    help="Flag ANY non-self activity, including root/system accounts")
    ap.add_argument("--quiet", action="store_true",
                    help="Don't print to stdout, only log to file")
    args = ap.parse_args()

    self_user = get_self_user()
    print(f"Self user: {self_user}", file=sys.stderr)

    if args.output:
        log_path = Path(args.output)
    else:
        DEFAULT_LOG_DIR.mkdir(parents=True, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d-%H%M%S")
        log_path = DEFAULT_LOG_DIR / f"contamination_log_{ts}.txt"

    log_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Logging to: {log_path}", file=sys.stderr)
    print(f"Check interval: {args.interval}s", file=sys.stderr)
    print(f"Press Ctrl+C to stop", file=sys.stderr)
    print(file=sys.stderr)

    header = (f"# Contamination monitor for {self_user} on serdelek\n"
              f"# Started: {datetime.now().isoformat()}\n"
              f"# Interval: {args.interval}s\n"
              f"# CPU threshold (non-self proc): {args.cpu_threshold}%\n"
              f"# Load threshold (5min): {args.load_threshold}\n"
              f"# Strict mode: {args.strict} (flags root/system if True)\n"
              f"#\n")

    with open(log_path, "w") as f:
        f.write(header)
        f.flush()

        stopped = {"value": False}
        def handle_sigint(sig, frame):
            stopped["value"] = True
            print("\nStopping monitor...", file=sys.stderr)
        signal.signal(signal.SIGINT, handle_sigint)

        contamination_count = 0
        check_count = 0
        first_contamination_ts = None
        last_contamination_ts = None

        try:
            while not stopped["value"]:
                ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

                users = get_logged_in_users()
                load = get_load_average()
                top_procs = get_top_cpu_processes(
                    n=3, exclude_users={self_user}
                )
                contaminated, warnings = check_contamination(
                    self_user=self_user,
                    cpu_threshold_pct=args.cpu_threshold,
                    load_threshold=args.load_threshold,
                    strict=args.strict,
                )

                check_count += 1
                if contaminated:
                    contamination_count += 1
                    if first_contamination_ts is None:
                        first_contamination_ts = ts
                    last_contamination_ts = ts

                status = format_status(ts, contaminated, warnings, users, load, top_procs)
                f.write(status + "\n")
                f.flush()

                if contaminated:
                    print(f"\n!!! {status}", file=sys.stderr)
                elif not args.quiet and check_count % 6 == 0:
                    print(f"  {status}", file=sys.stderr)

                for _ in range(args.interval * 10):
                    if stopped["value"]:
                        break
                    time.sleep(0.1)

        finally:
            duration_min = check_count * args.interval / 60.0
            summary = (
                f"\n# SESSION END: {datetime.now().isoformat()}\n"
                f"# Total checks: {check_count}\n"
                f"# Duration: {duration_min:.1f} min\n"
                f"# Contamination events: {contamination_count}/{check_count} "
                f"({100*contamination_count/max(check_count,1):.1f}%)\n"
            )
            if first_contamination_ts:
                summary += f"# First contamination: {first_contamination_ts}\n"
                summary += f"# Last contamination: {last_contamination_ts}\n"
            f.write(summary)
            print(summary, file=sys.stderr)

    return 0

if __name__ == "__main__":
    sys.exit(main())
