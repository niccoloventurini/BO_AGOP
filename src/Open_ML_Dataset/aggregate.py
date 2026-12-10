"""
Aggregate the JSON results of benchmark.py and compare them with Gedon et al. (UAI 2024), Appendix C.1.

Writes to --out_dir (default: results/):
  summary.csv            mean / std / number of seeds per (dataset, method, metric), ours and paper
  ranks.csv              average rank per method over the datasets we ran (lower is better)
  table_<metric>.tex     LaTeX tables in the style of Tables 1-2 (best bold, second underlined)

Notes
- The paper's values come from the detailed Appendix tables (paper_results.csv). In the paper's Table 2 the
  RMSE rows of cpu_act and pol are swapped with respect to Appendix Tables 4-5; the Appendix is consistent
  with the NLL and interval lengths, so it is used here.
- Like the paper (Appendix A.3), runs with |z-score| >= 3.5 within (dataset, method, metric) are removed.
- Runs on subsampled data (--max_train/--max_test) are ignored unless --include_subsampled is given.
- duplicates.csv: our NLL / RMSE on the test points with and without an exact duplicate in the training set
  (some datasets, e.g. wine_quality, contain many repeated rows).

Usage (from src/Open_ML_Dataset):  uv run python aggregate.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
METRICS = ["NLL", "RMSE", "CE", "IL"]
PAPER_METHODS = ["GP-RBF", "GP-Laplace", "deep Kernel Learning", "GP-ARD-RBF", "GP-ARD-Laplace",
                 "GP-ARD-Laplace-full", "GP-RFM-Laplace", "GP-RFM-Laplace-diag", "NGBoost", "CatBoost-Ensemble"]
SHORT = {"GP-RBF": "RBF", "GP-Laplace": "Laplace", "deep Kernel Learning": "deep KL", "GP-ARD-RBF": "ARD RBF",
         "GP-ARD-Laplace": "ARD Lap.", "GP-ARD-Laplace-full": "ARD Lap.-full", "GP-RFM-Laplace": "RFM",
         "GP-RFM-Laplace-diag": "RFM-diag", "NGBoost": "NGBoost", "CatBoost-Ensemble": "CatBoost"}


def method_label(r):
    label = r["model"]
    if r["kernel"] != "MahalanobisLaplace":
        label += f" ({r['kernel']})"
    if r["gp_stage"] != "thesis":
        label += f" [{r['gp_stage']}]"
    if r.get("tag"):
        label += f" {{{r['tag']}}}"
    return label


def load_ours(results_dir: Path, include_subsampled: bool):
    rows = []
    for f in sorted(results_dir.glob("*/*.json")):
        r = json.loads(f.read_text())
        if r.get("subsampled") and not include_subsampled:
            continue
        for m in METRICS:
            rows.append({"dataset": r["dataset"], "method": method_label(r), "seed": r["seed"],
                         "metric": m, "value": r["metrics"][m]})
    return pd.DataFrame(rows)


def load_duplicate_split(results_dir: Path, include_subsampled: bool):
    rows = []
    for f in sorted(results_dir.glob("*/*.json")):
        r = json.loads(f.read_text())
        if (r.get("subsampled") and not include_subsampled) or "metrics_by_duplicate" not in r:
            continue
        row = {"dataset": r["dataset"], "method": method_label(r), "seed": r["seed"],
               "frac_dup": r["fraction_test_with_duplicate"], "NLL": r["metrics"]["NLL"]}
        for key, short in (("with_duplicate", "dup"), ("without_duplicate", "no_dup")):
            m = r["metrics_by_duplicate"][key]
            row[f"NLL_{short}"] = m["NLL"] if m else np.nan
            row[f"RMSE_{short}"] = m["RMSE"] if m else np.nan
        rows.append(row)
    if not rows:
        return None
    return pd.DataFrame(rows).groupby(["dataset", "method"]).mean(numeric_only=True).drop(columns="seed")


def remove_outliers(df, z=3.5):
    g = df.groupby(["dataset", "method", "metric"])["value"]
    mean, std = g.transform("mean"), g.transform(lambda v: v.std(ddof=0))
    zscore = ((df["value"] - mean).abs() / std.where(std > 0)).fillna(0.0)
    out = df[zscore < z]
    n_removed = len(df) - len(out)
    if n_removed:
        print(f"removed {n_removed} outlier runs (|z| >= {z})")
    return out


def load_paper(path: Path):
    p = pd.read_csv(path, comment="#")
    rows = []
    for m in METRICS:
        col = m.lower()
        rows.append(pd.DataFrame({"dataset": p["dataset"], "method": p["method"], "metric": m,
                                  "mean": p[col], "std": p[f"{col}_std"], "n": 20, "source": "paper"}))
    return pd.concat(rows, ignore_index=True)


def fmt(mean, std):
    if not np.isfinite(mean):
        return "--"
    mag = np.floor(np.log10(abs(mean))) if mean != 0 else 0
    dec = int(max(0, min(4, 2 - mag)))  # ~3 significant digits
    return f"{mean:.{dec}f} \\scriptsize{{$\\pm${std:.{dec}f}}}"


def latex_table(summary, metric, methods, datasets):
    sub = summary[summary.metric == metric].set_index(["dataset", "method"])
    lines = [r"\begin{tabular}{l" + "c" * len(methods) + "}", r"\toprule",
             "Dataset & " + " & ".join(SHORT.get(m, m) for m in methods) + r" \\", r"\midrule"]
    for ds in datasets:
        vals = {m: sub.loc[(ds, m)] for m in methods if (ds, m) in sub.index}
        order = sorted(vals, key=lambda m: vals[m]["mean"])
        cells = []
        for m in methods:
            if m not in vals:
                cells.append("--"); continue
            c = fmt(vals[m]["mean"], vals[m]["std"])
            if m == order[0]:
                c = r"\textbf{" + c + "}"
            elif len(order) > 1 and m == order[1]:
                c = r"\underline{" + c + "}"
            cells.append(c)
        lines.append(ds.replace("_", r"\_") + " & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results_dir", default=str(HERE / "results"))
    ap.add_argument("--paper", default=str(HERE / "paper_results.csv"))
    ap.add_argument("--out_dir", default=None, help="default: results_dir")
    ap.add_argument("--include_subsampled", action="store_true")
    ap.add_argument("--no_outlier_removal", action="store_true")
    args = ap.parse_args()
    results_dir = Path(args.results_dir)
    out_dir = Path(args.out_dir or results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ours = load_ours(results_dir, args.include_subsampled)
    if ours.empty:
        raise SystemExit(f"no results found in {results_dir} (use --include_subsampled for quick-test runs)")
    if not args.no_outlier_removal:
        ours = remove_outliers(ours)
    ours_s = (ours.groupby(["dataset", "method", "metric"])["value"]
              .agg(mean="mean", std=lambda v: v.std(ddof=0), n="count").reset_index())
    ours_s["source"] = "ours"
    paper = load_paper(Path(args.paper))
    datasets = [d for d in paper.dataset.unique() if d in set(ours_s.dataset)]
    our_methods = sorted(ours_s.method.unique())
    summary = pd.concat([paper[paper.dataset.isin(datasets)], ours_s], ignore_index=True)
    summary.to_csv(out_dir / "summary.csv", index=False)

    methods = PAPER_METHODS + our_methods
    # average rank over datasets (only datasets where all our methods have results)
    piv = summary.pivot_table(index=["metric", "dataset"], columns="method", values="mean")[methods]
    ranks = piv.rank(axis=1, method="average").groupby(level="metric").mean().T[METRICS]
    ranks.to_csv(out_dir / "ranks.csv")

    for m in METRICS:
        (out_dir / f"table_{m.lower()}.tex").write_text(latex_table(summary, m, methods, datasets))

    # console report
    pd.set_option("display.width", 200)
    for m in ["NLL", "RMSE"]:
        print(f"\n=== {m} (lower is better); rank among {len(methods)} methods ===")
        rows = []
        for ds in datasets:
            row = {"dataset": ds}
            p = piv.loc[(m, ds)]
            best = p[PAPER_METHODS].idxmin()
            row["best paper"] = f"{SHORT[best]} {p[best]:.4g}"
            row["paper RFM"] = f"{p['GP-RFM-Laplace']:.4g}"
            row["paper ARD Lap."] = f"{p['GP-ARD-Laplace']:.4g}"
            r = p.rank()
            for om in our_methods:
                n = int(ours_s[(ours_s.dataset == ds) & (ours_s.method == om) & (ours_s.metric == m)]["n"].iloc[0]) \
                    if om in p and np.isfinite(p[om]) else 0
                row[om] = f"{p[om]:.4g} (#{int(r[om])}, n={n})" if np.isfinite(p[om]) else "--"
            rows.append(row)
        print(pd.DataFrame(rows).to_string(index=False))
    dup = load_duplicate_split(results_dir, args.include_subsampled)
    if dup is not None:
        dup.to_csv(out_dir / "duplicates.csv")
        best = paper[(paper.metric == "NLL")].groupby("dataset")["mean"].min().rename("paper best NLL")
        dup = dup.join(best, on="dataset")
        print("\n=== our NLL on test points with / without an exact duplicate in the training set (mean over seeds) ===")
        print(dup.round(4).to_string())
    print("\n=== average rank over datasets ===")
    print(ranks.round(2).sort_values("NLL").to_string())
    print(f"\nwritten: {out_dir / 'summary.csv'}, {out_dir / 'ranks.csv'}, {out_dir}/table_*.tex")


if __name__ == "__main__":
    main()