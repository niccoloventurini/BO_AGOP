"""
Quick regression test of the RFM update M <- AGOP^p (--agop_power), with the code of the repository.

On the two BO objectives (GP sample with the surrogate kernel, deterministic low-rank function; rank 5, as run_bo.py)
it fits GP-RFM [mle] and GP-RFM-ARD-each-it with the configuration of the b1500 runs (ard_lr 0.05, relative SPD
floor, median gamma, ARD ls max 50, Matern with --matern_ls gamma) for p in --powers, and reports on a test set:

  RMSE, NLL        prediction (y standardised with the training mean / std)
  rank             effective rank of the learned M, (sum lambda)^2 / sum lambda^2 (true M: column "true")
  align            alignment of the top-5 eigenvectors of M with those of the true metric, ||U_true^T U||_F^2 / 5
                   (1 = relevant subspace recovered; d = 5 with rank 5: always 1)
  cos              <M, M_true>_F / (||M|| ||M_true||): alignment that also weighs the eigenvalues

Mean over seeds. p = 1 is the thesis (and the b1500 runs).

    uv run python src/BO/test_agop_power.py                                   # all kernels, d = 10, 15, 4 seeds
    uv run python src/BO/test_agop_power.py --kernels Matern --dims 10 --seeds 0-1 --n 200   # smoke (~1 min)
    uv run python src/BO/test_agop_power.py --device cuda
"""

import argparse
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_bo  # noqa: E402
from utils import get_gpy_model  # noqa: E402
from utils.rfm_torch import RFMTorch, effective_rank  # noqa: E402
from utils.gp_fit import train_mle  # noqa: E402

warnings.filterwarnings("ignore")
MODELS = ["GP-RFM [mle]", "GP-RFM-ARD-each-it"]


def data(problem, kernel, d, n, n_test, seed):
    P = (run_bo.DeterministicProblem(d, seed, 5, 1.0, "cpu") if problem == "deterministic"
         else run_bo.GPSampleProblem(d, seed, 5, kernel, "cpu"))
    X = torch.rand(n + n_test, d, generator=torch.Generator().manual_seed(9), dtype=run_bo.DTYPE) * 2 - 1
    Y = torch.cat([P(X[i:i + 1]).reshape(-1) for i in range(n + n_test)]).double()
    return X[:n], Y[:n], X[n:], Y[n:], P.M_true


def evaluate(model, lik, X, y):
    model.eval(); lik.eval()
    p0 = next(model.parameters())
    with torch.no_grad():
        pred = lik(model(X.to(p0.device, p0.dtype)))
    mu, var = pred.mean.double().cpu(), pred.variance.double().cpu()
    return float(((mu - y) ** 2).mean().sqrt()), float((0.5 * torch.log(2 * np.pi * var) + 0.5 * (y - mu) ** 2 / var).mean())


def cos_sim(M, M_true):
    M = np.asarray(M, dtype=np.float64)
    return float(np.sum(M * M_true) / (np.linalg.norm(M) * np.linalg.norm(M_true)))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--problems", nargs="+", default=["deterministic", "gp_sample"])
    p.add_argument("--kernels", nargs="+", default=["MahalanobisLaplace", "LaplaceSquared", "Matern"])
    p.add_argument("--dims", default="10,15")
    p.add_argument("--seeds", default="0-3")
    p.add_argument("--powers", default="1,0.5,0.25")
    p.add_argument("--n", type=int, default=300)
    p.add_argument("--n_test", type=int, default=400)
    p.add_argument("--device", default="cpu")
    p.add_argument("--threads", type=int, default=4)
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    powers = [float(x) for x in args.powers.split(",")]
    t0 = time.time()

    for problem in args.problems:
        for kernel in args.kernels:
            mls = "gamma" if kernel == "Matern" else "one"
            for d in run_bo.parse_ints(args.dims):
                res, true_rank = {}, []
                for seed in run_bo.parse_ints(args.seeds):
                    Xtr, ytr, Xte, yte, M_true = data(problem, kernel, d, args.n, args.n_test, seed)
                    true_rank.append(effective_rank(M_true))
                    mu, sd = ytr.mean(), ytr.std()
                    ys, yts = (ytr - mu) / sd, (yte - mu) / sd
                    for pw in powers:
                        for model in MODELS:
                            ard = model == "GP-RFM-ARD-each-it"
                            torch.manual_seed(0)
                            rfm = RFMTorch(Xtr.numpy(), ys.float().numpy(), T=3, gamma=1.0, lam=1e-3, ARD=ard,
                                           each_iter=True, kernel_type=kernel, device=args.device, ard_lr=0.05,
                                           spd_floor="relative", gamma_mode="median", ard_ls_bounds=(0.05, 50.0),
                                           matern_ls=mls, agop_power=pw)
                            rfm.fit(trace_norm=True)
                            m, lik = get_gpy_model(Xtr=Xtr, ytr=ys.float(), M_=rfm.M_rfm, gamma_=float(rfm.gamma),
                                                   var_=float(rfm.output_scale) if ard else 1.0, no_noise=False,
                                                   kernel_type=kernel, trace_norm=True, matern_ls=mls)
                            if not ard:
                                train_mle(m, lik, Xtr, ys, 250, 0.01, torch.float64, next(m.parameters()).device)
                            rmse, nll = evaluate(m, lik, Xte, yts)
                            res.setdefault((model, pw), []).append(
                                [rmse, nll, effective_rank(rfm.M_rfm), run_bo.subspace_alignment(rfm.M_rfm, M_true, 5),
                                 cos_sim(rfm.M_rfm, M_true)])
                print(f"--- {problem} {kernel} d={d}  (mean over seeds {args.seeds}, n={args.n}; "
                      f"true M: rank {np.mean(true_rank):.2f})  [{time.time() - t0:.0f} s]", flush=True)
                print(f"   {'model':19s} {'p':>5}   {'RMSE':>6} {'NLL':>7} {'rank':>5} {'align':>6} {'cos':>6}")
                for model in MODELS:
                    for pw in powers:
                        r = np.mean(res[(model, pw)], axis=0)
                        print(f"   {model:19s} {pw:>5g}   {r[0]:6.3f} {r[1]:7.3f} {r[2]:5.2f} {r[3]:6.3f} {r[4]:6.3f}",
                              flush=True)


if __name__ == "__main__":
    main()
