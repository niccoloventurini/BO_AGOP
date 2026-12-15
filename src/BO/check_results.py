"""
Sanity checks of the BO results of one tag (run after the grid, before the figures).

  1. y finite in every case and model.
  2. gp_sample, --replay: the saved queries are fed again, in the original order (models in chain order), to a fresh
     oracle built with the current code and the case configuration; the values must be identical to the saved ones
     (max |dy| = 0 on the same machine). A difference means the case was produced by different oracle code
     (e.g. the Matern oracle before the float64 fix of 2026-12-15).
  3. gp_sample: maximum used for the regret, from the random grid or from the observed points (B5 in log_bo.md).
  4. Refit diagnostics at the bounds: ARD length-scale at its upper bound (gamma = 1 / ard_ls_max), noise at 1e-4,
     effective rank of M.
  5. Reruns recorded with --rerun_models.

    uv run python src/BO/check_results.py --tag b1500 --replay
    uv run python src/BO/check_results.py --tag b1500 --replay --kernels Matern --problems gp_sample
"""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_bo  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tag", default="b1500")
    p.add_argument("--results", default=str(HERE / "results"))
    p.add_argument("--problems", nargs="+", default=["gp_sample", "deterministic"])
    p.add_argument("--kernels", nargs="+", default=run_bo.KERNELS)
    p.add_argument("--replay", action="store_true", help="replay the gp_sample oracle (~10-30 s per case on CPU)")
    args = p.parse_args()
    torch.set_num_threads(2)

    files = []
    for f in sorted(Path(args.results).glob("*/d*/*.json")):
        r = json.loads(f.read_text())
        if (r.get("tag") or "") == args.tag and r["problem"] in args.problems and r["kernel"] in args.kernels:
            files.append((f, r))
    print(f"{len(files)} cases with tag {args.tag!r}\n")

    bad_y, replay, grid, reruns = [], [], [], []
    diag = defaultdict(lambda: defaultdict(list))
    for f, r in files:
        name = f"{r['problem']}/d{r['d']}/{r['kernel']} seed {r['seed']}"
        cfg = r["config"]
        # 1. finite values
        for m, out in r["results"].items():
            y = np.asarray(out["y"], dtype=float)
            if not np.all(np.isfinite(y)) or np.abs(y).max() > 1e3:
                bad_y.append(f"{name} {m}: max |y| {np.nanmax(np.abs(y)):.3g}, non-finite {np.sum(~np.isfinite(y))}")
            # 4. diagnostics
            ls_max = cfg.get("ard_ls_max", 5.0)
            for rf in out.get("refits", []):
                key = (r["kernel"], m)
                if m == "GP-RFM-ARD-each-it" and rf.get("gamma_rfm") is not None:
                    diag[key]["ls_at_max"].append(rf["gamma_rfm"] <= 1.0 / ls_max * 1.01)
                diag[key]["noise_floor"].append(rf.get("noise", 1.0) <= 1.05e-4)
                if rf.get("M_effective_rank") is not None:
                    diag[key]["eff_rank_d%d" % r["d"]].append(rf["M_effective_rank"])
        reruns += [f"{name} {x['model']} ({x['date']})" for x in r.get("reruns", [])]
        if r["problem"] != "gp_sample":
            continue
        # 3. maximum for the regret
        obs = r.get("reference_max_observed")
        if obs is not None:
            grid.append(r["reference_max"] - obs)
        # 2. replay
        if args.replay:
            npz = f.with_suffix(".npz")
            if not npz.exists():
                replay.append(f"{name}: no .npz")
                continue
            X = np.load(npz)
            prob = run_bo.GPSampleProblem(r["d"], r["seed"], cfg["rank"], r["kernel"], "cpu",
                                          cfg.get("oracle", "incremental"), cfg.get("oracle_device", "cpu"))
            dmax = abs(float(prob.first_Y.squeeze()) - r["results"][r["models"][0]]["y0"])
            for m in r["models"]:
                y_new = [float(prob(torch.as_tensor(x, dtype=run_bo.DTYPE).unsqueeze(0)).squeeze()) for x in X[m]]
                dmax = max(dmax, float(np.max(np.abs(np.asarray(y_new) - np.asarray(r["results"][m]["y"])))))
            replay.append(f"{'OK      ' if dmax == 0 else 'DIVERSO '} max|dy| = {dmax:.2e}  {name}")
            print(replay[-1], flush=True)

    print("\n1. y non finiti o |y| > 1e3:", "nessuno" if not bad_y else "")
    for b in bad_y:
        print("   ", b)
    if args.replay:
        n_bad = sum(not s.startswith("OK") for s in replay)
        print(f"\n2. replay dell'oracolo (gp_sample): {len(replay) - n_bad}/{len(replay)} identici")
    if grid:
        g = np.asarray(grid)
        print(f"\n3. massimo per il regret (gp_sample): dalla griglia in {np.mean(g > 1e-12) * 100:.0f} % dei casi; "
              f"differenza griglia - osservato: media {g.mean():.3f}, max {g.max():.3f}")
    print("\n4. diagnostica dei refit (frazione dei refit):")
    for key in sorted(diag):
        d = diag[key]
        parts = []
        if d["ls_at_max"]:
            parts.append(f"ARD ls al limite {np.mean(d['ls_at_max']) * 100:.0f} %")
        parts.append(f"rumore al minimo 1e-4 {np.mean(d['noise_floor']) * 100:.0f} %")
        parts += [f"rango eff. {k[9:]} {np.median(v):.1f}" for k, v in sorted(d.items()) if k.startswith("eff_rank")]
        print(f"   {key[0]:18s} {key[1]:18s} " + ", ".join(parts))
    print(f"\n5. ricalcoli (--rerun_models): {len(reruns)}")
    for x in reruns:
        print("   ", x)


if __name__ == "__main__":
    main()
