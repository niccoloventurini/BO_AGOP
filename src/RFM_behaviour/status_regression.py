"""
Status of the regression runs of one tag: per (problem, kernel, d) the seeds complete / partial (n done), error files,
non-finite predictive variances and running processes.

    uv run python src/RFM_behaviour/status_regression.py --tag r_mle500
    uv run python src/RFM_behaviour/status_regression.py --wait     # block until no run_regression.py is running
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
    """Python processes running run_regression.py (not the shells of the tmux windows)."""
    try:
        out = subprocess.run(["ps", "-eo", "pid,args"], capture_output=True, text=True).stdout.splitlines()
    except FileNotFoundError:
        return []
    return [l for l in out if re.match(r"^\s*\d+\s+\S*python[0-9.]*\s+\S*run_regression\.py\b", l)]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tag", default="")
    p.add_argument("--results", default=str(HERE / "results"))
    p.add_argument("--seeds", type=int, default=5, help="expected seeds per (problem, kernel, d)")
    p.add_argument("--wait", action="store_true", help="wait until no run_regression.py process is running")
    args = p.parse_args()
    if args.wait:
        while running_processes():
            time.sleep(300)
        print("no run_regression.py running")
        return

    table = defaultdict(lambda: {"complete": [], "partial": [], "bad_var": 0, "time": 0.0})
    for f in sorted(Path(args.results).glob("*/d*/*.json")):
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
            table[key]["partial"].append(f"seed {r['seed']} (n done: {len(r['results'])}/{len(r.get('n_list', []))})")
        for res in r["results"].values():
            for m in res.values():
                table[key]["bad_var"] += int(m.get("n_bad_var", 0) or 0) + int(m.get("nan_removed_test", 0) or 0)
                table[key]["time"] += float(m.get("time_fit", 0.0)) + float(m.get("time_eval", 0.0))

    print(f"tag {args.tag!r}: complete seeds per (problem, kernel, d), expected {args.seeds} each\n")
    tot = 0
    for key in sorted(table):
        t = table[key]
        tot += len(t["complete"])
        flag = "" if len(t["complete"]) == args.seeds else "  <--"
        print(f"{key[0]:13s} {key[1]:18s} d={key[2]:<3} complete {len(t['complete'])}/{args.seeds} "
              f"{sorted(t['complete'])}  time {t['time'] / 60:6.1f} min  bad var {t['bad_var']}{flag}")
        for s in t["partial"]:
            print(f"      partial: {s}")
    errors = sorted((Path(args.results) / "errors").glob("*.txt")) if (Path(args.results) / "errors").exists() else []
    print(f"\ncomplete cases: {tot}; error files: {len(errors)}")
    for e in errors:
        print(f"   {e.name}")
    procs = running_processes()
    print(f"running run_regression.py processes: {len(procs)}")


if __name__ == "__main__":
    main()
