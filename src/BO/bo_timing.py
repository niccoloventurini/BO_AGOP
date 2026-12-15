"""
Time estimate of a BO grid run with run_bo.py, measured on the machine where it will run.

Measures, for each d, the pieces of one BO iteration with run_bo's own functions and options: acquisition step
(SingleTaskGP + LogEI optimisation) at several n, the surrogate fit of every model at several n, the GP oracle (gp_sample).
Interpolates in log-log between the measured n and sums over the iterations (acquisition every iteration, fit every
--refit_every iterations) to give minutes per (problem, d, seed) and the wall time of the grid.

    CUDA_VISIBLE_DEVICES= uv run python src/BO/bo_timing.py --dims 5,10,15 --budgets 1000,1500 --threads 2
    CUDA_VISIBLE_DEVICES= uv run python src/BO/bo_timing.py --dims 10 --ns 100,500 --budgets 500 --quick   # few min
    uv run python src/BO/bo_timing.py --dims 5,10,15 --budgets 1000,1500 --device cuda               # on the GPU

Options after the known ones are passed to run_bo.py's parser (e.g. --ard_lr 0.05 --spd_floor relative ...).
The estimate is for one process with --threads threads; parallel tmux windows share the CPU (see --windows).
"""

import argparse
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import torch
import gpytorch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_bo  # noqa: E402
from botorch.acquisition import LogExpectedImprovement  # noqa: E402
from botorch.models import SingleTaskGP  # noqa: E402
from botorch.optim import optimize_acqf  # noqa: E402
from utils import TorchStandardScaler, IncrementalGPOracle  # noqa: E402

warnings.filterwarnings("ignore")


def timed(f, reps=1):
    ts = []
    for _ in range(reps):
        t = time.perf_counter()
        out = f()
        ts.append(time.perf_counter() - t)
    return float(np.median(ts)), out


def interp(ns, ts, n):
    """log-log linear interpolation; below the smallest n: its time; above the largest: extrapolated in log-log
    with the last slope (at least 0)."""
    ln, lt = np.log(ns), np.log(np.maximum(ts, 1e-6))
    if n <= ns[0] or len(ns) == 1:
        return float(ts[0])
    if n >= ns[-1]:
        slope = max((lt[-1] - lt[-2]) / (ln[-1] - ln[-2]), 0.0)
        return float(np.exp(lt[-1] + slope * (np.log(n) - ln[-1])))
    return float(np.exp(np.interp(np.log(n), ln, lt)))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dims", default="5,10,15")
    p.add_argument("--ns", default="100,500,1000,1500", help="n at which the pieces are measured")
    p.add_argument("--budgets", default="1000,1500")
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--problems", type=int, default=2, help="number of problems in the grid")
    p.add_argument("--kernels", type=int, default=3, help="number of kernels in the grid")
    p.add_argument("--windows", type=int, default=6, help="parallel tmux windows (one per problem x kernel)")
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--quick", action="store_true", help="one repetition of the acquisition instead of two")
    known, rest = p.parse_known_args()
    args = run_bo.build_parser().parse_args(["--problems", "deterministic", "--threads", str(known.threads)] + rest)
    torch.set_num_threads(known.threads)
    gpytorch.settings.max_cholesky_size(args.max_cholesky_size).__enter__()
    dims = run_bo.parse_ints(known.dims)
    ns = sorted(run_bo.parse_ints(known.ns))
    budgets = run_bo.parse_ints(known.budgets)
    models = [m for m in run_bo.MODELS if m in args.models]
    print(f"device {args.device}  torch threads {torch.get_num_threads()}  kernel {args.kernel}  y_norm {args.y_norm}  "
          f"models {models}")

    res = {}
    for d in dims:
        prob = run_bo.DeterministicProblem(d, 0, args.rank, args.bound, args.device)
        Xall = (torch.rand(max(ns), d, generator=torch.Generator().manual_seed(0)) * 2 - 1).to(args.device)
        Yall = torch.cat([prob(Xall[i:i + 1]) for i in range(max(ns))])
        bounds = torch.stack([torch.full((d,), -1.0), torch.full((d,), 1.0)]).to(args.device, torch.double)
        raw = args.raw_samples or min(2048, 64 * d)
        rst = args.num_restarts or min(40, 10 + d // 2)
        acq, fit, orc = [], {m: [] for m in models}, []
        for m in models:  # warm-up (first calls are slower: imports, allocations)
            run_bo.fit_surrogate(m, Xall[:30], TorchStandardScaler().fit_transform(Yall[:30]), args, args.ard_no_noise,
                                 args.device)
        for n in ns:
            X, Y = Xall[:n], Yall[:n]
            Yn = TorchStandardScaler().fit_transform(Y)
            for m in models:
                torch.manual_seed(0)
                t, out = timed(lambda: run_bo.fit_surrogate(m, X, Yn, args, args.ard_no_noise, args.device))
                fit[m].append(t)
                if m == "GP-RFM":
                    covar, mean, lik = out[0], out[1], out[2]

            def acq_step():
                gp = SingleTaskGP(X.double(), Yn.double(), covar_module=covar, mean_module=mean, outcome_transform=None)
                gp.likelihood = lik
                gp.eval(); gp.likelihood.eval()
                lei = LogExpectedImprovement(gp, best_f=Yn.max(), maximize=True)
                return optimize_acqf(lei, bounds=bounds, q=1, num_restarts=rst, raw_samples=raw,
                                     options={"maxiter": args.acq_maxiter})
            acq.append(timed(acq_step, reps=1 if known.quick else 2)[0])
            # oracle (gp_sample): cost of one query with ~3n points already in the oracle (3 models share it)
            O = IncrementalGPOracle(None, None, torch.Generator(device=args.device).manual_seed(0), d=d, device=args.device,
                                    dtype=torch.float32, kernel=args.kernel,
                                    low_rank=list(range(max(d - args.rank, 0))))
            Xo = (torch.rand(3 * n, d, generator=torch.Generator().manual_seed(1)) * 2 - 1).to(args.device)
            t0 = time.perf_counter()
            for i in range(3 * n):
                O.add_point(Xo[i:i + 1])
            orc.append((time.perf_counter() - t0) / (3 * n))
            print(f"d={d} n={n}: acquisition {acq[-1]:.2f} s | fit " +
                  " | ".join(f"{m} {fit[m][-1]:.1f} s" for m in models) + f" | oracle {orc[-1] * 1e3:.1f} ms/point",
                  flush=True)
        res[d] = (acq, fit, orc)

    print("\nEstimate (one process, minutes):")
    for B in budgets:
        tot_case = {"deterministic": 0.0, "gp_sample": 0.0}
        for d in dims:
            acq, fit, orc = res[d]
            per_model = {}
            for m in models:
                t_acq = sum(interp(ns, acq, i + 1) for i in range(B))
                t_fit = sum(interp(ns, fit[m], i + 1) for i in range(0, B, args.refit_every))
                per_model[m] = (t_acq + t_fit) / 60
            t_orc = sum(interp(ns, orc, i + 1) for i in range(len(models) * B)) / 60
            case = sum(per_model.values())
            print(f"  budget {B}, d={d}: " + ", ".join(f"{m} {v:.0f}" for m, v in per_model.items()) +
                  f"  -> case (all models) deterministic {case:.0f}, gp_sample {case + t_orc + 0.5:.0f}")
            tot_case["deterministic"] += case
            tot_case["gp_sample"] += case + t_orc + 0.5
        one_window = {k: v * known.seeds for k, v in tot_case.items()}  # one (problem, kernel): all d x seeds
        grid = (one_window["deterministic"] + one_window["gp_sample"]) / 2 * known.problems * known.kernels
        waves = int(np.ceil(known.problems * known.kernels / known.windows))
        print(f"  budget {B}: one (problem, kernel) window, dims {dims} x {known.seeds} seeds: deterministic "
              f"{one_window['deterministic'] / 60:.1f} h, gp_sample {one_window['gp_sample'] / 60:.1f} h; "
              f"whole grid {grid / 60:.1f} h of CPU-process time, ~{max(one_window.values()) * waves / 60:.1f} h wall "
              f"with {known.windows} windows x {known.threads} threads (if the machine has "
              f"{known.windows * known.threads} free cores)")


if __name__ == "__main__":
    main()