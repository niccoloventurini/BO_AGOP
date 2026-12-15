"""
Figures and summary of the BO runs written by run_bo.py.

For every (problem, kernel, tag) found in --results: minimum regret (best value found so far) vs number of observed
points, mean ± std over seeds, one panel per dimension (thesis Fig. 6.9 / 6.11), and a CSV with the minimum regret
at a few budgets. Several configurations can be overlaid with --overlay. A configuration is named by its tag
("notag" for runs without --tag).

    uv run python src/BO/plot_bo.py                                    # every configuration, one figure each
    uv run python src/BO/plot_bo.py --configs b1000 b1500 --overlay       # two configurations in the same panels
"""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
COLORS = {"GP-ARD": "#7b5ea7", "GP-RFM": "#d1495b", "GP-RFM-ARD-each-it": "#c98a2b"}
LINESTYLES = ["-", "--", ":", "-."]


def load(results_dir):
    """runs[(problem, kernel, config)][d][model] = list over seeds of the minimum regret curve."""
    runs = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    seeds = defaultdict(lambda: defaultdict(list))
    for f in sorted(Path(results_dir).glob("*/d*/*.json")):
        r = json.loads(f.read_text())
        if not r.get("complete"):
            continue
        key = (r["problem"], r["kernel"], r["tag"] or "notag")
        for model, out in r["results"].items():
            regret = r["reference_max"] - np.asarray(out["y"])
            runs[key][r["d"]][model].append(np.minimum.accumulate(regret))
        seeds[key][r["d"]].append(r["seed"])
    return runs, seeds


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", default=str(HERE / "results"))
    p.add_argument("--out", default=str(HERE / "figures"))
    p.add_argument("--configs", nargs="*", default=None, help="configurations to plot (default: all)")
    p.add_argument("--overlay", action="store_true", help="all configurations in the same panels (line style)")
    p.add_argument("--budgets", default="100,250,500", help="budgets reported in the CSV")
    args = p.parse_args()

    runs, seeds = load(args.results)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    budgets = [int(b) for b in args.budgets.split(",")]
    keys = [k for k in runs if args.configs is None or k[2] in args.configs]

    rows = []
    for (problem, kernel, tag) in keys:
        for d, models in sorted(runs[(problem, kernel, tag)].items()):
            for model, curves in models.items():
                a = np.stack(curves)
                for b in budgets:
                    if b <= a.shape[1]:
                        rows.append({"problem": problem, "kernel": kernel, "config": tag, "d": d, "model": model,
                                     "n_seeds": a.shape[0], "budget": b, "min_regret_mean": a[:, b - 1].mean(),
                                     "min_regret_std": a[:, b - 1].std()})
    with open(out / "summary.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]) if rows else ["empty"])
        w.writeheader()
        w.writerows(rows)

    groups = defaultdict(list)  # one figure per (problem, kernel) [+ tag unless overlay]
    for k in keys:
        groups[(k[0], k[1]) if args.overlay else k].append(k[2])
    for gkey, tags in groups.items():
        problem, kernel = gkey[0], gkey[1]
        dims = sorted({d for t in tags for d in runs[(problem, kernel, t)]})
        fig, axes = plt.subplots(1, len(dims), figsize=(5 * len(dims), 4), squeeze=False)
        for ax, d in zip(axes[0], dims):
            for ti, tag in enumerate(tags):
                for model, curves in runs[(problem, kernel, tag)].get(d, {}).items():
                    a = np.stack(curves)
                    x = np.arange(1, a.shape[1] + 1)
                    m, s = a.mean(0), a.std(0)
                    label = model + (f" [{tag}]" if len(tags) > 1 else "")
                    ax.plot(x, m, color=COLORS.get(model), ls=LINESTYLES[ti % 4], lw=2, label=label)
                    ax.fill_between(x, np.maximum(m - s, 1e-12), m + s, color=COLORS.get(model), alpha=0.15)
            n = sorted({len(seeds[(problem, kernel, t)][d]) for t in tags})
            ax.set(yscale="log", xlabel="Number of observed points n", title=f"{kernel} (d = {d}), seeds: {n}")
            ax.grid(True, which="both", ls="--", lw=0.4)
        axes[0][0].set_ylabel("min regret")
        axes[0][-1].legend(fontsize=8)
        fig.suptitle(f"{problem}  —  {', '.join(tags)}")
        fig.tight_layout()
        name = f"min_regret_{problem}_{kernel}_{'_vs_'.join(tags)}"
        for ext in ("png", "pdf"):
            fig.savefig(out / f"{name}.{ext}", dpi=150)
        plt.close(fig)
        print("saved", out / f"{name}.png")
    print("saved", out / "summary.csv")


if __name__ == "__main__":
    main()