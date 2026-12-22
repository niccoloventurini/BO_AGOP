"""
Figures and tables of the regression runs written by run_regression.py: RMSE and NLL only (thesis Sec. 6.1 layout).

For every configuration (tag; "notag" without --tag) and problem found in --results, in --out/<config>/:
  winner_<problem>.png     winning maps (thesis Fig. 6.4 / 6.6 / A.4 / A.5): rows RMSE and NLL, one column per kernel;
                           cell (n, d) coloured by the model with the lowest mean over seeds, text = seeds it wins
  curves_<problem>_rmse.png, curves_<problem>_nll.png
                           metric vs n, rows = kernels, columns = d (thesis Fig. 6.5 / 6.7 / A.1-A.3 / A.6-A.10);
                           gp_sample RMSE also with the posterior mean of the true GP (black dashed, with its band)
  table_<problem>.tex      mean ± std of RMSE and NLL at --table_n (best mean in bold)
  summary.csv, wins.csv    the numbers behind the figures (mean, std, median, quartiles; seeds won, seeds beating GP-ARD)
Bands (--band): iqr (median and 25-75 %, default) or std (mean ± 1 std, as in the thesis). --pdf also saves PDFs.

    uv run python src/RFM_behaviour/plot_regression.py --configs r_mle500_ard300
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
METRICS = ["rmse", "nll"]
MNAME = {"rmse": "RMSE", "nll": "NLL"}


def load(results_dir, configs):
    """runs[config][problem][kernel][d][n][model][metric] = {seed: value}; ref[...][d][n] = {seed: rmse of true GP}"""
    tree = lambda: defaultdict(tree)
    runs, ref = tree(), tree()
    for f in sorted(Path(results_dir).glob("*/d*/*.json")):
        r = json.loads(f.read_text())
        config = r.get("tag") or "notag"
        if configs and config not in configs:
            continue
        for n, res in r["results"].items():
            for model, vals in res.items():
                for metric in METRICS:
                    v = vals.get(metric)
                    if isinstance(v, (int, float)):
                        runs[config][r["problem"]][r["kernel"]][r["d"]][int(n)][model].setdefault(metric, {})[r["seed"]] = v
            t = r.get("rmse_true_posterior", {}).get(n)
            if t is not None:
                ref[config][r["problem"]][r["kernel"]][r["d"]].setdefault(int(n), {})[r["seed"]] = float(t)
    return runs, ref


def stats(values):
    a = np.asarray(list(values), dtype=float)
    a = a[np.isfinite(a)]
    if a.size == 0:
        return dict(n_seeds=0, mean=np.nan, std=np.nan, median=np.nan, q25=np.nan, q75=np.nan)
    return dict(n_seeds=int(a.size), mean=a.mean(), std=a.std(), median=np.median(a),
                q25=np.quantile(a, 0.25), q75=np.quantile(a, 0.75))


def centre_band(st, band):
    if band == "std":
        c = np.array([s["mean"] for s in st]); sd = np.array([s["std"] for s in st])
        return c, c - sd, c + sd
    return (np.array([s["median"] for s in st]), np.array([s["q25"] for s in st]), np.array([s["q75"] for s in st]))


def kernels_of(by_k):
    return [k for k in KERNELS if k in by_k]


def summary_and_wins(runs, out):
    rows, wins = [], []
    for problem, by_k in runs.items():
        for kernel in kernels_of(by_k):
            for d, by_n in sorted(by_k[kernel].items()):
                for n, by_m in sorted(by_n.items()):
                    models = [m for m in MODELS if m in by_m]
                    for metric in METRICS:
                        vals = {m: by_m[m].get(metric, {}) for m in models}
                        st = {m: stats(vals[m].values()) for m in models}
                        for m in models:
                            rows.append(dict(problem=problem, kernel=kernel, d=d, n=n, model=m, metric=metric, **st[m]))
                        fin = {m: s["mean"] for m, s in st.items() if np.isfinite(s["mean"])}
                        winner = min(fin, key=fin.get) if fin else ""
                        seeds = sorted(set.intersection(*[set(v) for v in vals.values()])) if models else []
                        won = {m: 0.0 for m in models}
                        beats = {m: 0 for m in models}
                        for s in seeds:
                            best = min(vals[m][s] for m in models)
                            top = [m for m in models if vals[m][s] == best]
                            for m in top:
                                won[m] += 1.0 / len(top)
                            if "GP-ARD" in vals:
                                for m in models:
                                    beats[m] += int(vals[m][s] < vals["GP-ARD"][s])
                        wins.append(dict(problem=problem, kernel=kernel, d=d, n=n, metric=metric, winner=winner,
                                         seeds=len(seeds), **{f"won_{SHORT[m]}": round(won[m], 2) for m in models},
                                         **{f"beats_ARD_{SHORT[m]}": beats[m] for m in models if m != "GP-ARD"}))
    for name, data in (("summary.csv", rows), ("wins.csv", wins)):
        if data:
            fields = list(dict.fromkeys(k for r in data for k in r))
            with open(out / name, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=fields)
                w.writeheader()
                w.writerows(data)
    return wins


def save(fig, path, pdf):
    fig.savefig(path.with_suffix(".png"), bbox_inches="tight", dpi=150)
    if pdf:
        fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def winner_maps(wins, out, pdf):
    cmap = ListedColormap([COLORS[m] for m in MODELS])
    for problem in sorted({w["problem"] for w in wins}):
        ws = [w for w in wins if w["problem"] == problem]
        kernels = [k for k in KERNELS if any(w["kernel"] == k for w in ws)]
        fig, axes = plt.subplots(len(METRICS), len(kernels), figsize=(5.6 * len(kernels), 2.9 * len(METRICS)),
                                 squeeze=False)
        for i, metric in enumerate(METRICS):
            for j, kernel in enumerate(kernels):
                ax = axes[i][j]
                wk = [w for w in ws if w["kernel"] == kernel and w["metric"] == metric]
                ds, ns = sorted({w["d"] for w in wk}), sorted({w["n"] for w in wk})
                grid = np.full((len(ds), len(ns)), np.nan)
                for w in wk:
                    if w["winner"]:
                        r, c = ds.index(w["d"]), ns.index(w["n"])
                        grid[r, c] = MODELS.index(w["winner"])
                        ax.text(c, r, f"{w.get('won_' + SHORT[w['winner']], 0):g}/{w['seeds']}", ha="center",
                                va="center", fontsize=8, color="white")
                ax.imshow(grid, cmap=cmap, vmin=-0.5, vmax=len(MODELS) - 0.5, aspect="auto", origin="lower")
                ax.set_xticks(range(len(ns)), [str(n) for n in ns], fontsize=8)
                ax.set_yticks(range(len(ds)), [str(d) for d in ds])
                if i == len(METRICS) - 1:
                    ax.set_xlabel("# training points n")
                if j == 0:
                    ax.set_ylabel(f"{MNAME[metric]}\ndimension d")
                if i == 0:
                    ax.set_title(KNAME[kernel], fontsize=10)
        handles = [plt.Rectangle((0, 0), 1, 1, color=COLORS[m]) for m in MODELS]
        fig.legend(handles, [SHORT[m] for m in MODELS], loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=3,
                   frameon=False)
        fig.suptitle(f"{problem}: model with the lowest mean (text: seeds won by it)", fontsize=11)
        fig.tight_layout()
        save(fig, out / f"winner_{problem}", pdf)


def curves(runs, ref, out, band, pdf):
    for problem, by_k in runs.items():
        kernels = kernels_of(by_k)
        ds = sorted({d for k in kernels for d in by_k[k]})
        for metric in METRICS:
            fig, axes = plt.subplots(len(kernels), len(ds), figsize=(4.3 * len(ds), 3.2 * len(kernels)), squeeze=False)
            for i, kernel in enumerate(kernels):
                for j, d in enumerate(ds):
                    ax = axes[i][j]
                    by_n = by_k[kernel].get(d, {})
                    ns = sorted(by_n)
                    for m in MODELS:
                        pts = [(n, stats(by_n[n][m].get(metric, {}).values())) for n in ns if m in by_n[n]]
                        pts = [(n, s) for n, s in pts if s["n_seeds"] > 0]
                        if not pts:
                            continue
                        x = np.array([n for n, _ in pts])
                        c, lo, hi = centre_band([s for _, s in pts], band)
                        ax.plot(x, c, "o-", ms=3, color=COLORS[m], label=SHORT[m])
                        ax.fill_between(x, lo, hi, color=COLORS[m], alpha=0.2)
                    r = ref.get(problem, {}).get(kernel, {}).get(d) if metric == "rmse" else None
                    if r:
                        x = sorted(r)
                        c, lo, hi = centre_band([stats(r[n].values()) for n in x], band)
                        ax.plot(x, c, "k--", lw=1, label="true GP")
                        ax.fill_between(x, lo, hi, color="k", alpha=0.08)
                    if metric == "rmse":
                        ax.set_yscale("log")
                    ax.grid(True, which="both", lw=0.3, alpha=0.5)
                    if i == 0:
                        ax.set_title(f"d = {d}", fontsize=10)
                    if j == 0:
                        ax.set_ylabel(f"{KNAME[kernel]}\n{MNAME[metric]}", fontsize=9)
                    if i == len(kernels) - 1:
                        ax.set_xlabel("# training points n")
            axes[0][0].legend(fontsize=8)
            fig.suptitle(f"{problem}: {MNAME[metric]} ({'median, 25-75 %' if band != 'std' else 'mean ± std'})",
                         fontsize=11)
            fig.tight_layout()
            save(fig, out / f"curves_{problem}_{metric}", pdf)


def latex_tables(runs, out, table_n):
    for problem, by_k in runs.items():
        lines = [r"\begin{tabular}{llr" + "cc" * len(MODELS) + "}", r"\toprule",
                 r"kernel & $d$ & $n$ & " + " & ".join(rf"\multicolumn{{2}}{{c}}{{{SHORT[m]}}}" for m in MODELS)
                 + r" \\", " & & & " + " & ".join(["RMSE & NLL"] * len(MODELS)) + r" \\"]
        for kernel in kernels_of(by_k):
            body = []
            for d in sorted(by_k[kernel]):
                for n in [n for n in table_n if n in by_k[kernel][d]]:
                    row = by_k[kernel][d][n]
                    cells = {}
                    for metric in METRICS:
                        st = {m: stats(row[m].get(metric, {}).values()) for m in MODELS if m in row}
                        best = min((s["mean"] for s in st.values() if np.isfinite(s["mean"])), default=np.nan)
                        for m, s in st.items():
                            txt = f"{s['mean']:.3g} $\\pm$ {s['std']:.2g}"
                            cells[(m, metric)] = rf"\textbf{{{txt}}}" if s["mean"] == best else txt
                    body.append(f"{KNAME[kernel]} & {d} & {n} & "
                                + " & ".join(cells.get((m, k), "--") for m in MODELS for k in METRICS) + r" \\")
            if body:
                lines += [r"\midrule"] + body
        lines += [r"\bottomrule", r"\end{tabular}"]
        (out / f"table_{problem}.tex").write_text("\n".join(lines) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", default=str(HERE / "results"))
    p.add_argument("--configs", nargs="*", default=None, help="tags to plot ('notag' = no tag); default: all")
    p.add_argument("--band", choices=["iqr", "std"], default="iqr")
    p.add_argument("--table_n", default="100,500,1000,1500")
    p.add_argument("--pdf", action="store_true", help="also save the figures as PDF")
    p.add_argument("--out", default=str(HERE / "figures"))
    args = p.parse_args()
    runs, ref = load(args.results, set(args.configs) if args.configs else None)
    if not runs:
        print("no results found")
        return
    for config, by_p in runs.items():
        out = Path(args.out) / config
        out.mkdir(parents=True, exist_ok=True)
        wins = summary_and_wins(by_p, out)
        winner_maps(wins, out, args.pdf)
        curves(by_p, ref.get(config, {}), out, args.band, args.pdf)
        latex_tables(by_p, out, [int(v) for v in args.table_n.split(",")])
        print(f"{config}: {sorted(f.name for f in out.iterdir())}")


if __name__ == "__main__":
    main()
