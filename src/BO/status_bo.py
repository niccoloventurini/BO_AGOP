"""
Status of the BO runs of one tag: complete / partial cases per (problem, kernel, d), models done, reruns, errors and
running processes.

    uv run python src/BO/status_bo.py --tag b1500
    uv run python src/BO/status_bo.py --wait     # block until no run_bo.py is running (to chain runs)
"""

import argparse
import json
import re
import subprocess
import time
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent


def running_processes():
    """Python processes running run_bo.py (not the shells of the tmux windows, whose command line also contains it)."""
    try:
        out = subprocess.run(["ps", "-eo", "pid,args"], capture_output=True, text=True).stdout.splitlines()
    except FileNotFoundError:
        return []
    return [l for l in out if re.match(r"^\s*\d+\s+\S*python[0-9.]*\s+\S*run_bo\.py\b", l)]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tag", default="b1500")
    p.add_argument("--results", default=str(HERE / "results"))
    p.add_argument("--seeds", type=int, default=5, help="expected seeds per (problem, kernel, d)")
    p.add_argument("--wait", action="store_true", help="wait until no run_bo.py process is running, then exit")
    args = p.parse_args()
    if args.wait:
        while running_processes():
            time.sleep(300)
        print("no run_bo.py running")
        return

    suffix = f"_{args.tag}_seed" if args.tag else "_seed"
    table = defaultdict(lambda: {"complete": [], "partial": [], "reruns": 0})
    for f in sorted(Path(args.results).glob(f"*/d*/*{suffix}*.json")):
        try:
            r = json.loads(f.read_text())
        except Exception:
            table[("?", f.name, "?")]["partial"].append(f"{f.name} (unreadable)")
            continue
        if (r.get("tag") or "") != args.tag:
            continue
        key = (r["problem"], r["kernel"], r["d"])
        if r.get("complete"):
            table[key]["complete"].append(r["seed"])
        else:
            done = ", ".join(r.get("results", {}).keys()) or "none"
            table[key]["partial"].append(f"seed {r['seed']} (models done: {done})")
        table[key]["reruns"] += len(r.get("reruns", []))

    print(f"tag {args.tag!r}: complete cases per (problem, kernel, d), expected {args.seeds} each\n")
    print(f"{'problem':14s} {'kernel':19s} {'d':>3s}  {'complete':>8s}  {'reruns':>6s}  partial")
    total = 0
    for key in sorted(table):
        t = table[key]
        total += len(t["complete"])
        print(f"{key[0]:14s} {key[1]:19s} {key[2]:>3}  {len(t['complete']):>4d}/{args.seeds:<3d}  {t['reruns']:>6d}  "
              + ("; ".join(t["partial"]) or "-"))
    print(f"\ntotal complete: {total}")

    errors = sorted((Path(args.results) / "errors").glob(f"*{args.tag}*")) if args.tag else []
    print(f"error files: {len(errors)}" + "".join(f"\n  {e.name}" for e in errors))
    procs = running_processes()
    print(f"running run_bo.py processes: {len(procs)}")
    logs = sorted((HERE / "logs").glob(f"run_bo_*_{args.tag}_*.log"), key=lambda f: f.stat().st_mtime)[-6:]
    for lf in logs:
        age = (time.time() - lf.stat().st_mtime) / 60
        last = lf.read_text().strip().splitlines()[-1][:110] if lf.stat().st_size else ""
        print(f"  {lf.name}: last write {age:.0f} min ago | {last}")


if __name__ == "__main__":
    main()