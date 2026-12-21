"""
Figures and tables of the regression runs written by run_regression.py (thesis Sec. 6.1 layout).

For every (problem, kernel, config) found in --results (a configuration is named by its tag, "notag" without --tag):
  winner_<metric>_<problem>_<config>.png/.pdf   winning maps (thesis Fig. 6.4 / 6.6 / A.4 / A.5): one panel per kernel,
        cell (n, d) coloured by the model with the lowest mean over seeds, with the number of seeds it wins
  curves_<metric>_<problem>_<kernel>_<config>.png/.pdf   metric vs n, one panel per d (thesis Fig. 6.5 / 6.7);
        for gp_sample and RMSE also the RMSE of the posterior mean of the true GP (dashed, "true GP")
  summary.csv   mean, std, median, quartiles per (problem, kernel, config, d, n, model, metric)
  wins.csv      per (problem, kernel, config, d, n, metric): winner of the mean, seeds won by each model (ties split),
                seeds where each model beats GP-ARD
  table_<problem>_<config>.tex   mean ± std of RMSE and NLL at --table_n (best in bold)

Bands (--band): iqr (median and 25-75 %, default) or std (mean ± 1 std, as in the thesis).

    uv run python src/RFM_behaviour/plot_regression.py --configs r_mle500
    uv run python src/RFM_behaviour/plot_regression.py --configs r_mle500 --metrics rmse nll coverage95 --band std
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
from matplotlib.colors import ListedColormap

HERE = Path(__file__).resolve().parent
MODELS = ["GP-ARD", "GP-RFM", "GP-RFM-ARD-each-it"]
COLORS = {"GP-ARD": "#7b5ea7", "GP-RFM": "#d1495b", "GP-RFM-ARD-each-it": "#c98a2b"}
SHORT = {"GP-ARD": "ARD", "GP-RFM": "RFM", "GP-RFM-ARD-each-it": "each-it"}
KERNELS = ["MahalanobisLaplace", "LaplaceSquared", "Matern"]
KNAME = {"MahalanobisLaplace": "Laplace (Mahalanobis)", "LaplaceSquared": "Squared exponential", "Matern": "Matérn 3/2"}
LOWER_IS_BETTER = {"rmse": True, "nll": True, "nll_train": True, "rmse_train": True, "interval95": True}


def load(results_dir, configs):
    """runs[(problem, kernel, config)][d][n][model][metric] = {seed: value}; ref[(problem, kernel, config)][d][n] = {seed: rmse}"""
    runs = defaultdict(lambda: defaultdict(lambda: defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))))
    ref = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))
    for f in sorted(Path(results_dir).glob("*/d*/*.json")):
        r = json.loads(f.read_text())
        config = r.get("tag") or "notag"
        if configs and config not in configs:
            continue
        key = (r["problem"], r["kernel"], config)
        for n, res in r["results"].items():
            for model, vals in res.items():
                for metric, v in vals.items():
                    if isinstance(v, (int, float)) and v is not None:
                        runs[key][r["d"]][int(n)][model][metric][r["seed"]] = float(v)
            t = r.get("rmse_true_posterior", {}).get(n)
            if t is not None:
                ref[key][r["d"]][int(n)][r["seed"]] = float(t)
    return runs, ref


def stats(values):
    a = np.asarray(values, dtype=float)
    a = a[np.isfinite(a)]
    if a.size == 0:
        return dict(n_seeds=0, mean=np.nan, std=np.nan, median=np.nan, q25=np.nan, q75=np.nan)
    return dict(n_seeds=int(a.size), mean=a.mean(), std=a.std(), median=np.median(a),
                q25=np.quantile(a, 0.25), q75=np.quantile(a, 0.75))


def better(metric):
    if metric == "coverage95":  # closest to 0.95
        return lambda v: -abs(v - 0.95)
    return (lambda v: -v) if LOWER_IS_BETTER.get(metric, True) else (lambda v: v)


def write_summary(runs, out, metrics):
    rows, wins = [], []
    for (problem, kernel, config), by_d in sorted(runs.items()):
        for d, by_n in sorted(by_d.items()):
            for n, by_m in sorted(by_n.items()):
                models = [m for m in MODELS if m in by_m]
                for metric in metrics:
                    score = better(metric)
                    for m in models:
                        rows.append(dict(problem=problem, kernel=kernel, config=config, d=d, n=n, model=m, metric=metric,
                                         **stats(list(by_m[m][metric].values()))))
                    means = {m: stats(list(by_m[m][metric].values()))["mean"] for m in models}
                    fin = {m: v for m, v in means.items() if np.isfinite(v)}
                    winner = max(fin, key=lambda m: score(fin[m])) if fin else ""
                    seeds = sorted(set.intersection(*[set(by_m[m][metric]) for m in models])) if models else []
                    won = {m: 0.0 for m in models}
                    beats = {m: 0 for m in models}
                    for s in seeds:
                        sc = {m: score(by_m[m][metric][s]) for m in models}
                        best = max(sc.values())
                        top = [m for m in models if sc[m] == best]
                        for m in top:
                            won[m] += 1.0 / len(top)
                        if "GP-ARD" in sc:
                            for m in models:
                                beats[m] += int(sc[m] > sc["GP-ARD"])
                    wins.append(dict(problem=problem, kernel=kernel, config=config, d=d, n=n, metric=metric,
                                     winner=winner, seeds=len(seeds),
                                     **{f"won_{SHORT[m]}": round(won[m], 2) for m in models},
                                     **{f"beats_ARD_{SHORT[m]}": beats[m] for m in models if m != "GP-ARD"}))
    for name, data in (("summary.csv", rows), ("wins.csv", wins)):
        if not data:
            continue
        fields = list(dict.fromkeys(k for r in data for k in r))
        with open(out / name, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(data)
    return wins


def winner_maps(wins, out, metrics):
    cmap = ListedColormap([COLORS[m] for m in MODELS])
    groups = defaultdict(list)
    for w in wins:
        groups[(w["problem"], w["config"], w["metric"])].append(w)
    for (problem, config, metric), ws in groups.items():
        if metric not in metrics:
            continue
        kernels = [k for k in KERNELS if any(w["kernel"] == k for w in ws)]
        fig, axes = plt.subplots(1, len(kernels), figsize=(6.2 * len(kernels), 3.2), squeeze=False)
        for ax, kernel in zip(axes[0], kernels):
            wk = [w for w in ws if w["kernel"] == kernel]
            ds = sorted({w["d"] for w in wk})
            ns = sorted({w["n"] for w in wk})
            grid = np.full((len(ds), len(ns)), np.nan)
            for w in wk:
                if w["winner"]:
                    i, j = ds.index(w["d"]), ns.index(w["n"])
                    grid[i, j] = MODELS.index(w["winner"])
                    won = w.get(f"won_{SHORT[w['winner']]}", "")
                    ax.text(j, i, f"{won:g}/{w['seeds']}", ha="center", va="center", fontsize=7, color="white")
            ax.imshow(grid, cmap=cmap, vmin=-0.5, vmax=len(MODELS) - 0.5, aspect="auto", origin="lower")
            ax.set_xticks(range(len(ns)), [str(n) for n in ns], rotation=60, fontsize=7)
            ax.set_yticks(range(len(ds)), [str(d) for d in ds])
            ax.set_xlabel("# training points n")
            ax.set_ylabel("dimension d")
            ax.set_title(KNAME.get(kernel, kernel), fontsize=10)
        handles = [plt.Rectangle((0, 0), 1, 1, color=COLORS[m]) for m in MODELS]
        fig.legend(handles, [SHORT[m] for m in MODELS], loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=3, frameon=False)
        fig.suptitle(f"lowest mean {metric} ({problem}, {config}); text: seeds won by the winner", y=1.02, fontsize=10)
        for ext in ("png", "pdf"):
            fig.savefig(out / f"winner_{metric}_{problem}_{config}.{ext}", bbox_inches="tight", dpi=150)
        plt.close(fig)


def curves(runs, ref, out, metrics, band):
    for (problem, kernel, config), by_d in sorted(runs.items()):
        ds = sorted(by_d)
        for metric in metrics:
            fig, axes = plt.subplots(1, len(ds), figsize=(4.6 * len(ds), 3.6), squeeze=False)
            for ax, d in zip(axes[0], ds):
                ns = sorted(by_d[d])
                for m in MODELS:
                    st = [stats(list(by_d[d][n][m][metric].values())) if m in by_d[d][n] else None for n in ns]
                    if all(s is None or s["n_seeds"] == 0 for s in st):
                        continue
                    ok = [i for i, s in enumerate(st) if s is not None and s["n_seeds"] > 0]
                    x = np.array([ns[i] for i in ok])
                    if band == "std":
                        c = np.array([st[i]["mean"] for i in ok]); s = np.array([st[i]["std"] for i in ok])
                        lo, hi = c - s, c + s
                    else:
                        c = np.array([st[i]["median"] for i in ok])
                        lo, hi = np.array([st[i]["q25"] for i in ok]), np.array([st[i]["q75"] for i in ok])
                    ax.plot(x, c, "o-", ms=3, color=COLORS[m], label=SHORT[m])
                    ax.fill_between(x, lo, hi, color=COLORS[m], alpha=0.2)
                if metric == "rmse" and problem == "gp_sample" and ref.get((problem, kernel, config), {}).get(d):
                    r = ref[(problem, kernel, config)][d]
                    x = sorted(r)
                    ax.plot(x, [np.median(list(r[n].values())) if band != "std" else np.mean(list(r[n].values()))
                                for n in x], "k--", lw=1, label="true GP")
                if metric in ("rmse", "rmse_train", "interval95"):
                    ax.set_yscale("log")
                if metric == "coverage95":
                    ax.axhline(0.95, color="grey", lw=0.8, ls=":")
                ax.set_xlabel("# training points n")
                ax.set_title(f"d = {d}", fontsize=10)
                ax.grid(True, which="both", lw=0.3, alpha=0.5)
            axes[0][0].set_ylabel(metric)
            axes[0][0].legend(fontsize=8)
            fig.suptitle(f"{problem}, {KNAME.get(kernel, kernel)}, {config} "
                         f"({'median, 25-75 %' if band != 'std' else 'mean ± std'})", fontsize=10)
            fig.tight_layout()
            for ext in ("png", "pdf"):
                fig.savefig(out / f"curves_{metric}_{problem}_{kernel}_{config}.{ext}", bbox_inches="tight", dpi=150)
            plt.close(fig)


def latex_tables(runs, out, table_n):
    groups = defaultdict(dict)
    for (problem, kernel, config), by_d in runs.items():
        groups[(problem, config)][kernel] = by_d
    for (problem, config), by_k in groups.items():
        lines = [r"\begin{tabular}{llr" + "cc" * len(MODELS) + "}", r"\toprule",
                 "kernel & $d$ & $n$ & " + " & ".join(rf"\multicolumn{{2}}{{c}}{{{SHORT[m]}}}" for m in MODELS)
                 + r" \\", " & & & " + " & ".join(["RMSE & NLL"] * len(MODELS)) + r" \\", r"\midrule"]
        for kernel in [k for k in KERNELS if k in by_k]:
            n_rows = len(lines)
            for d in sorted(by_k[kernel]):
                for n in [n for n in table_n if n in by_k[kernel][d]]:
                    row = by_k[kernel][d][n]
                    cells = {}
                    for metric in ("rmse", "nll"):
                        st = {m: stats(list(row[m][metric].values())) for m in MODELS if m in row}
                        best = min((s["mean"] for s in st.values() if np.isfinite(s["mean"])), default=np.nan)
                        for m, s in st.items():
                            txt = f"{s['mean']:.3g} $\\pm$ {s['std']:.2g}"
                            cells[(m, metric)] = rf"\textbf{{{txt}}}" if s["mean"] == best else txt
                    lines.append(f"{KNAME[kernel]} & {d} & {n} & " + " & ".join(
                        cells.get((m, k), "--") for m in MODELS for k in ("rmse", "nll")) + r" \\")
            if len(lines) > n_rows:
                lines.append(r"\midrule")
        if lines[-1] == r"\midrule":
            lines[-1] = r"\bottomrule"
        else:
            lines.append(r"\bottomrule")
        lines.append(r"\end{tabular}")
        (out / f"table_{problem}_{config}.tex").write_text("\n".join(lines) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", default=str(HERE / "results"))
    p.add_argument("--configs", nargs="*", default=None, help="tags to plot ('notag' = no tag); default: all")
    p.add_argument("--metrics", nargs="+", default=["rmse", "nll"],
                   help="any metric of the JSON: rmse, nll, rmse_train, nll_train, coverage95, interval95, "
                        "M_effective_rank, subspace_alignment, noise, ...")
    p.add_argument("--band", choices=["iqr", "std"], default="iqr")
    p.add_argument("--table_n", default="100,500,1000,1500")
    p.add_argument("--out", default=str(HERE / "figures"))
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    runs, ref = load(args.results, set(args.configs) if args.configs else None)
    if not runs:
        print("no results found")
        return
    wins = write_summary(runs, out, args.metrics)
    winner_maps(wins, out, args.metrics)
    curves(runs, ref, out, args.metrics, args.band)
    latex_tables(runs, out, [int(v) for v in args.table_n.split(",")])
    print(f"written to {out}: summary.csv, wins.csv, winner maps, curves, LaTeX tables")


if __name__ == "__main__":
    main()
