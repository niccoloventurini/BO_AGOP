"""
Figures and summary of the BO runs written by run_bo.py.

For every (problem, kernel, tag) found in --results: minimum regret (best value found so far) vs number of observed
points, one panel per dimension (thesis Fig. 6.9 / 6.11), a CSV with statistics at a few budgets and a paired
comparison seed by seed (the three models of one seed share the same objective, so they can be compared directly).
Several configurations can be overlaid with --overlay. A configuration is named by its tag ("notag" without --tag).

Bands (--band):
  iqr    median and 25-75 % quantiles over seeds (default; readable on a log scale)
  logse  geometric mean and ± 1 standard error, both computed on log10(regret)
  std    mean ± 1 std, as in the thesis (mean - std is often <= 0, so on a log scale the band falls to the floor)
On a log scale a regret of exactly 0 cannot be drawn: values below --floor are drawn at --floor (dotted line). In
gp_sample the regret is relative to the best observed value, so the model that found it has regret exactly 0.

Outputs in --out:
  min_regret_<problem>_<kernel>_<tag>.png/.pdf   curves
  summary.csv   mean, std, median, quartiles, geometric mean per (problem, kernel, config, d, model, budget)
  wins.csv      per (problem, kernel, config, d, budget): seeds won by each model (ties split), mean rank,
                and seeds where each model beats GP-ARD

    uv run python src/BO/plot_bo.py --configs b1500 --budgets 100,250,500,1000,1500
    uv run python src/BO/plot_bo.py --configs b1500 --band std                   # thesis-style bands
    uv run python src/BO/plot_bo.py --configs b1000 b1500 --overlay              # two configurations in the same panels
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
SHORT = {"GP-ARD": "ARD", "GP-RFM": "RFM", "GP-RFM-ARD-each-it": "each-it"}
LINESTYLES = ["-", "--", ":", "-."]
BASELINE = "GP-ARD"


def load(results_dir):
    """runs[(problem, kernel, config)][d][model] = {seed: minimum regret curve}."""
    runs = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))
    for f in sorted(Path(results_dir).glob("*/d*/*.json")):
        r = json.loads(f.read_text())
        if not r.get("complete"):
            continue
        key = (r["problem"], r["kernel"], r["tag"] or "notag")
        for model, out in r["results"].items():
            regret = np.maximum(r["reference_max"] - np.asarray(out["y"], dtype=float), 0.0)
            runs[key][r["d"]][model][r["seed"]] = np.minimum.accumulate(regret)
    return runs


def stack(curves):
    """Seeds sorted, curves cut to the shortest length: array (n_seeds, n)."""
    seeds = sorted(curves)
    n = min(len(curves[s]) for s in seeds)
    return seeds, np.stack([curves[s][:n] for s in seeds])


def band(a, kind, floor):
    """Centre line and band over seeds (axis 0)."""
    if kind == "iqr":
        lo, mid, hi = np.quantile(a, [0.25, 0.5, 0.75], axis=0)
    elif kind == "logse":
        la = np.log10(np.maximum(a, floor))
        m, se = la.mean(0), la.std(0, ddof=1) / np.sqrt(a.shape[0]) if a.shape[0] > 1 else 0.0 * la.mean(0)
        mid, lo, hi = 10 ** m, 10 ** (m - se), 10 ** (m + se)
    else:  # std
        m, s = a.mean(0), a.std(0)
        mid, lo, hi = m, m - s, m + s
    return np.maximum(mid, floor), np.maximum(lo, floor), np.maximum(hi, floor)


def paired(models, budget, tol):
    """Seed-by-seed comparison at one budget, over the seeds common to all models.
    Returns n_seeds, wins (ties split), mean rank (1 = best), seeds where each model beats / ties the baseline."""
    common = sorted(set.intersection(*[set(c) for c in models.values()]))
    names = list(models)
    R = np.array([[models[m][s][min(budget, len(models[m][s])) - 1] for m in names] for s in common])
    wins = dict.fromkeys(names, 0.0)
    ranks = np.zeros(len(names))
    for row in R:
        best = row.min()
        winners = [i for i, v in enumerate(row) if v <= best + tol]
        for i in winners:
            wins[names[i]] += 1.0 / len(winners)
        # rank with ties averaged
        for i, v in enumerate(row):
            ranks[i] += 1 + np.sum(row < v - tol) + 0.5 * (np.sum(np.abs(row - v) <= tol) - 1)
    ranks /= max(len(common), 1)
    vs_base = {}
    if BASELINE in names:
        b = R[:, names.index(BASELINE)]
        for i, m in enumerate(names):
            if m != BASELINE:
                vs_base[m] = (int(np.sum(R[:, i] < b - tol)), int(np.sum(np.abs(R[:, i] - b) <= tol)))
    return len(common), wins, dict(zip(names, ranks)), vs_base


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", default=str(HERE / "results"))
    p.add_argument("--out", default=str(HERE / "figures"))
    p.add_argument("--configs", nargs="*", default=None, help="configurations to plot (default: all)")
    p.add_argument("--overlay", action="store_true", help="all configurations in the same panels (line style)")
    p.add_argument("--budgets", default="100,250,500,1000,1500", help="budgets reported in the CSVs")
    p.add_argument("--band", choices=["iqr", "logse", "std"], default="iqr", help="centre line and band (see above)")
    p.add_argument("--floor", type=float, default=1e-4, help="smallest regret drawn on the log scale")
    p.add_argument("--tie_tol", type=float, default=1e-9, help="regrets closer than this count as a tie")
    p.add_argument("--no_print", action="store_true", help="do not print the paired comparison")
    args = p.parse_args()

    runs = load(args.results)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    budgets = [int(b) for b in args.budgets.split(",")]
    keys = sorted(k for k in runs if args.configs is None or k[2] in args.configs)
    if not keys:
        raise SystemExit(f"no complete runs for configs {args.configs} in {args.results}")

    # ---------------- summary.csv
    rows = []
    for key in keys:
        for d, models in sorted(runs[key].items()):
            for model, curves in models.items():
                _, a = stack(curves)
                for b in budgets:
                    if b > a.shape[1]:
                        continue
                    v = a[:, b - 1]
                    q25, q50, q75 = np.quantile(v, [0.25, 0.5, 0.75])
                    rows.append({"problem": key[0], "kernel": key[1], "config": key[2], "d": d, "model": model,
                                 "n_seeds": len(v), "budget": b, "min_regret_mean": v.mean(), "min_regret_std": v.std(),
                                 "median": q50, "q25": q25, "q75": q75,
                                 "geo_mean": 10 ** np.log10(np.maximum(v, args.floor)).mean(),
                                 "n_zero": int(np.sum(v <= args.tie_tol))})
    with open(out / "summary.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    # ---------------- wins.csv + printed table
    wrows, lines = [], []
    for key in keys:
        for d, models in sorted(runs[key].items()):
            n_max = min(len(c) for m in models.values() for c in m.values())
            for b in budgets:
                if b > n_max:
                    continue
                n, wins, ranks, vs_base = paired(models, b, args.tie_tol)
                row = {"problem": key[0], "kernel": key[1], "config": key[2], "d": d, "budget": b, "n_seeds": n}
                for m in models:
                    row[f"wins_{m}"] = wins[m]
                    row[f"mean_rank_{m}"] = ranks[m]
                for m, (better, tie) in vs_base.items():
                    row[f"beats_{BASELINE}_{m}"] = better
                    row[f"ties_{BASELINE}_{m}"] = tie
                wrows.append(row)
                win_s = "  ".join(f"{SHORT.get(m, m)} {wins[m]:g}" for m in models)
                vs_s = "  ".join(f"{SHORT.get(m, m)}>ARD {bt}/{n}" for m, (bt, _) in vs_base.items())
                lines.append(f"{key[0]:<14}{key[1]:<20}{d:>3}{b:>6}   vittorie: {win_s}   |  {vs_s}")
    fields = sorted({k for r in wrows for k in r}, key=lambda k: list(wrows[0]).index(k) if k in wrows[0] else 99)
    with open(out / "wins.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(wrows)
    if not args.no_print:
        print(f"{'problem':<14}{'kernel':<20}{'d':>3}{'n':>6}   seed vinti (pareggi divisi)  |  seed in cui batte GP-ARD")
        print("\n".join(lines))

    # ---------------- figures
    groups = defaultdict(list)  # one figure per (problem, kernel) [+ tag unless overlay]
    for k in keys:
        groups[(k[0], k[1]) if args.overlay else k].append(k[2])
    band_label = {"iqr": "median, band 25-75 %", "logse": "geometric mean ± 1 s.e. (log10)", "std": "mean ± 1 std"}
    for gkey, tags in groups.items():
        problem, kernel = gkey[0], gkey[1]
        dims = sorted({d for t in tags for d in runs[(problem, kernel, t)]})
        fig, axes = plt.subplots(1, len(dims), figsize=(5 * len(dims), 4), squeeze=False)
        for ax, d in zip(axes[0], dims):
            n_seeds = set()
            for ti, tag in enumerate(tags):
                for model, curves in runs[(problem, kernel, tag)].get(d, {}).items():
                    seeds, a = stack(curves)
                    n_seeds.add(len(seeds))
                    x = np.arange(1, a.shape[1] + 1)
                    mid, lo, hi = band(a, args.band, args.floor)
                    label = model + (f" [{tag}]" if len(tags) > 1 else "")
                    ax.plot(x, mid, color=COLORS.get(model), ls=LINESTYLES[ti % 4], lw=2, label=label)
                    if len(tags) == 1:
                        ax.fill_between(x, lo, hi, color=COLORS.get(model), alpha=0.18, lw=0)
            ax.axhline(args.floor, color="0.5", ls=":", lw=1)
            ax.set(yscale="log", xlabel="Number of observed points n", ylim=(args.floor / 2, None),
                   title=f"{kernel} (d = {d}), {'/'.join(map(str, sorted(n_seeds)))} seeds")
            ax.grid(True, which="major", ls="--", lw=0.4)
        axes[0][0].set_ylabel(f"min regret ({band_label[args.band]})")
        axes[0][-1].legend(fontsize=8)
        note = "  (regret relative to the best observed value)" if problem == "gp_sample" else ""
        fig.suptitle(f"{problem}  —  {', '.join(tags)}{note}")
        fig.tight_layout()
        name = f"min_regret_{problem}_{kernel}_{'_vs_'.join(tags)}"
        if args.band != "iqr":
            name += f"_{args.band}"
        for ext in ("png", "pdf"):
            fig.savefig(out / f"{name}.{ext}", dpi=150)
        plt.close(fig)
        print("saved", out / f"{name}.png")
    print("saved", out / "summary.csv")
    print("saved", out / "wins.csv")


if __name__ == "__main__":
    main()