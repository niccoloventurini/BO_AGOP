"""
Bayesian optimisation experiments of the thesis (Sec. 5.5 / 6.2), one parametrised script for both objectives.
Options, names and defaults follow src/Open_ML_Dataset/benchmark.py.

Replaces src/BO/opti_from_GP_sample_low_rank_3_mod.py (problem `gp_sample`) and
src/BO/opti_low_rank_deterministic_3_mod.py (problem `deterministic`). With `--rfm_backend numpy --y_norm thesis`
(and `--ard_no_noise` for gp_sample) the BO loop is exactly the one of those scripts: see src/BO/test_run_bo_equivalence.py.

Protocol (thesis): n0 = 1 random point in [-1, 1]^d, budget 500 iterations, LogEI (BoTorch optimize_acqf), surrogate
re-fitted every 20 iterations (kernel hyper-parameters / metric fixed in between, data updated every iteration),
low-rank objective of rank 5. Models (same names as the OpenML benchmark):

  GP-ARD              baseline: diagonal metric, all hyper-parameters by Adam (utils.train_gp)
  GP-RFM              metric M from RFM/AGOP (T=3, tr(M)=d), gamma = 1, output scale 1, noise learned
  GP-RFM-ARD-each-it  eigenvalues of M re-scaled by a GP-ARD fit after every RFM iteration
  --gp_stage mle      GP-RFM models (--mle_models, default both): gamma, output scale and noise then fitted by MLE
                      (as on OpenML; final OpenML configuration: --mle_models GP-RFM)

Problems (--problems, one or both):
  gp_sample      objective = one draw from a GP with a rotated rank-5 metric (utils.GPOracle). The function is not
                 drawn in advance: every query is sampled conditionally on all the previous ones. The models of a
                 (d, seed) share the oracle and run one after the other (GP-ARD, GP-RFM, GP-RFM-ARD-each-it), so they
                 all optimise the same sample path (thesis, Sec. 5.5). Keep the same --models when comparing tags.
                 The maximum of the sample path (for the regret) is estimated at the end from a random grid.
  deterministic  f(x) = exp(-||A x||^2 / 2), A rotated PSD of rank 5 (utils.low_rank_deterministic); max = 1 at x = 0.

Output: one JSON per (problem, d, kernel, tag, seed) with all the models of the case, in
--out_dir/<problem>/d<d>/<kernel>[_<tag>]_seed<s>.json (the full configuration, gp_stage included, is in the JSON), written after every model (an interrupted case is resumed: finished models are skipped; for
gp_sample their queries are replayed into the oracle), plus an .npz with the queried points. Console output also in
--log_dir. Figures: src/BO/plot_bo.py.

Defaults = thesis, except where marked (OpenML, or changed on 2026-12-16). Options that change the method:
  --ard_lr, --ard_iters, --spd_floor, --rfm_gamma, --ard_ls_max, --gp_stage   as on OpenML (final OpenML configuration:
        --ard_lr 0.05 --spd_floor relative --rfm_gamma median --ard_ls_max 50, with --gp_stage mle for GP-RFM)
  --y_norm            default 'always' (y standardised at every iteration, BoTorch Standardize off); 'thesis'
                      reproduces the thesis scripts (standardised only above 100 points, then again by BoTorch)
  --ard_kernel        default 'match' (2026-12-16): ARD step with the surrogate kernel (Laplace / squared exponential /
                      Matern 3/2, gamma of that kernel); 'laplace' = thesis (Laplace whatever the surrogate kernel)
  --ard_no_noise      noise of GP-RFM-ARD-each-it initialised at 1e-4 (thesis gp_sample script); default as OpenML
  --regret_grid box   gp_sample: grid for the maximum uniform in [-1, 1]^d
  --matern_ls         Matern: default 'gamma' (2026-12-16): length-scale sqrt3/gamma in the RFM and GP-RFM models;
                      'one' = thesis (length-scale 1, gamma unused). The AGOP uses the gradient of that kernel in both.
  --agop_power 0.5    RFM update M <- AGOP^0.5 (eigenvalues to the power, same eigenvectors); thesis: 1
Fixes of 2026-12-16 (config key "code_rev"): the Matern GP-RFM surrogate given to BoTorch now contains the metric M
(before, deepcopy(covar_module) dropped it: Matern GP-RFM results before this date are invalid); AGOP gradients exact for
LaplaceSquared (factor 2 gamma) and Matern with matern_ls='one'; no cap of gamma at 20 in the GP-RFM.
Numerics (no change of method): --oracle incremental (default; 'exact' = thesis GPOracle), --max_cholesky_size 10000
(GPyTorch stays exact above 800 points).

Examples (from the repository root; BO runs on CPU, keep the GPU free):
  CUDA_VISIBLE_DEVICES= uv run python src/BO/run_bo.py --problems deterministic --dims 10 --seeds 0 --budget 40
  CUDA_VISIBLE_DEVICES= uv run python src/BO/run_bo.py --problems gp_sample deterministic --dims 10,30,50 --seeds 0-4
  CUDA_VISIBLE_DEVICES= uv run python src/BO/run_bo.py --problems gp_sample deterministic --seeds 0-4 \
      --ard_lr 0.05 --spd_floor relative --rfm_gamma median --ard_ls_max 50 --tag v2
"""

from __future__ import annotations

import argparse
import copy
import datetime
import gc
import json
import platform
import subprocess
import sys
import time
import traceback
import warnings
from pathlib import Path

import numpy as np
import torch
import gpytorch
from botorch.acquisition import LogExpectedImprovement
from botorch.models import SingleTaskGP
from botorch.optim import optimize_acqf

from utils import GPOracle, IncrementalGPOracle, RFM, train_gp, get_gpy_model, TorchStandardScaler, low_rank_deterministic
from utils.rfm_torch import RFMTorch
from utils.gp_fit import train_mle

warnings.filterwarnings("ignore", category=gpytorch.utils.warnings.GPInputWarning)
warnings.filterwarnings("ignore", message="optimizer contains a parameter group with duplicate parameters")

HERE = Path(__file__).resolve().parent
MODELS = ["GP-ARD", "GP-RFM", "GP-RFM-ARD-each-it"]  # canonical order (= order of the thesis scripts)
KERNELS = ["MahalanobisLaplace", "LaplaceSquared", "Matern"]
DTYPE = torch.float32                                 # data dtype of the thesis scripts



# ----------------------------------------------------------------------------------------------------------
# Objectives
# ----------------------------------------------------------------------------------------------------------
class GPSampleProblem:
    """Thesis `opti_from_GP_sample_low_rank_3_mod.py`: GPOracle with a rotated metric of rank `rank`."""

    def __init__(self, d, seed, rank, kernel, device, oracle="incremental", oracle_device="cpu"):
        self.d, self.seed, self.device, self.oracle_device = d, seed, device, oracle_device
        gen = torch.Generator(device="cpu").manual_seed(seed)
        self.low_rank_idx = torch.randperm(d, generator=gen)[:int(d - rank)].tolist()
        self.true_idx = [i for i in range(d) if i not in self.low_rank_idx]
        # the oracle lives on oracle_device (default CPU, whatever --device): its factor grows to (3 x budget)^2 and on a
        # shared GPU the cached blocks of the growing matrix exhausted the memory; on CPU it costs ~1-3 ms per point
        g_oracle = torch.Generator(device=oracle_device).manual_seed(seed)
        oracle_cls = IncrementalGPOracle if oracle == "incremental" else GPOracle
        self.oracle = oracle_cls(X_prior=None, y_prior=None, g_oracle=g_oracle, d=d, device=oracle_device, dtype=DTYPE,
                               force_zeros=None, kernel=kernel, low_rank=self.low_rank_idx)
        self.first_X = copy.deepcopy(self.oracle.X_prior).to(device)
        self.first_Y = copy.deepcopy(self.oracle.y_prior).to(device)
        self.M_true = self.oracle.M.detach().cpu().numpy().astype(np.float64)

    def __call__(self, x):
        return self.oracle.add_point(x.to(self.oracle_device)).to(self.device)

    def reference_max(self, grid):
        """Best value of the sample path: max over a random grid and all queried points (thesis: grid on the
        coordinates `true_idx`, others ~0; 'box': uniform in [-1, 1]^d)."""
        true_idx = self.true_idx if grid == "thesis" else None
        return float(self.oracle.get_regret(max=True, n_grid=5000, true_idx=true_idx))


class DeterministicProblem:
    """Thesis `opti_low_rank_deterministic_3_mod.py`: f(x) = exp(-||A x||^2 / 2), A PSD of rank `rank`."""

    def __init__(self, d, seed, rank, b, device):
        self.d, self.seed, self.rank, self.b, self.device = d, seed, rank, b, device
        rng = np.random.default_rng(seed)
        gen = torch.Generator(device="cpu").manual_seed(seed)
        low_rank_idx = torch.randperm(d, generator=gen)[:int(d - rank)].tolist()
        ls = np.exp(rng.uniform(np.log(0.3), np.log(2.0), size=d))
        w = 1 / (ls ** 2)
        w[low_rank_idx] = 0
        A_rot, _ = np.linalg.qr(rng.standard_normal((d, d)))
        self.A = A_rot.T @ np.diag(w) @ A_rot
        X0, y0 = low_rank_deterministic(n=1, d=d, rank=rank, seed=seed, b=b, A=self.A, Xtr=None)
        self.first_X = torch.tensor(X0, device=device, dtype=DTYPE)
        self.first_Y = torch.tensor(y0, device=device, dtype=DTYPE).unsqueeze(-1)
        self.M_true = self.A

    def __call__(self, x):
        _, y = low_rank_deterministic(n=1, d=self.d, seed=self.seed, Xtr=x.cpu().numpy(), A=self.A, b=self.b,
                                      rank=self.rank)
        return torch.tensor(y, device=self.device, dtype=DTYPE).unsqueeze(-1)

    def reference_max(self, grid):
        _, y = low_rank_deterministic(n=1, d=self.d, seed=self.seed, Xtr=np.zeros((1, self.d)), A=self.A, b=self.b,
                                      rank=self.rank)
        return float(y.item())


# ----------------------------------------------------------------------------------------------------------
# Surrogates
# ----------------------------------------------------------------------------------------------------------
def to_numpy(M):
    """Metric as float64 numpy array (it can be a torch tensor on the GPU)."""
    if torch.is_tensor(M):
        M = M.detach().cpu().numpy()
    return np.asarray(M, dtype=np.float64)


def subspace_alignment(M, M_true, r):
    """||U_true^T U||_F^2 / r with U, U_true the top-r eigenvectors of M, M_true: 1 = relevant subspace recovered,
    r/d = random."""
    M = to_numpy(M)
    M = 0.5 * (M + M.T)
    U = np.linalg.eigh(M)[1][:, -r:]
    U_true = np.linalg.eigh(0.5 * (M_true + M_true.T))[1][:, -r:]
    return float(np.linalg.norm(U_true.T @ U) ** 2 / r)


ARD_MATCH = {"MahalanobisLaplace": "laplace", "LaplaceSquared": "squared", "Matern": "matern"}
CODE_REV = "2026-12-16"  # stored in the config: Matern surrogate with M, exact AGOP gradients, no gamma cap


def ard_fit_kernel(args):
    """Kernel of the ARD step (train_gp_ARD): the surrogate kernel ('match') or Laplace (thesis)."""
    return ARD_MATCH[args.kernel] if args.ard_kernel == "match" else "laplace"


def fit_surrogate(name, train_X, Yn, args, no_noise, device):
    """Returns covar_module, mean_module, likelihood and a dict of diagnostics (same calls as the thesis)."""
    if name == "GP-ARD":
        model, lik, _, _, M, gamma, *_ = train_gp(
            T=args.gp_ard_iters, X_train=train_X.to(dtype=DTYPE), y_train=Yn.to(dtype=DTYPE), X_test=None,
            y_test=None, full_metric=False, kernel_type=args.kernel, anisotropic=True, lr=args.gp_ard_lr)
        info = {"gamma": None if gamma is None else float(gamma)}
        if M is None or np.ndim(M) < 2:  # Matern: metric = diag(1 / lengthscale^2)
            ls = model.covar_module.base_kernel.lengthscale.detach().cpu().numpy().ravel()
            M = np.diag(1.0 / ls ** 2) if ls.size == train_X.shape[1] else np.eye(train_X.shape[1]) / ls[0] ** 2
    else:
        Xn = train_X.to(device="cpu").numpy()
        yn = Yn.to(device="cpu").numpy().flatten()
        ard = name == "GP-RFM-ARD-each-it"
        ard_kernel = ard_fit_kernel(args)
        if args.rfm_backend == "numpy":
            rfm = RFM(X_train=Xn, y_train=yn, T=args.rfm_iters, gamma=1.0, eps=1e-3, lam=args.lam, ARD=ard,
                      each_iter=True, kernel_type=args.kernel, ard_iters=args.ard_iters, ard_lr=args.ard_lr,
                      ard_ls_bounds=(0.05, args.ard_ls_max), ard_kernel=ard_kernel)
        else:
            rfm = RFMTorch(Xn, yn, T=args.rfm_iters, gamma=1.0, lam=args.lam, ARD=ard, each_iter=True,
                           kernel_type=args.kernel, device=args.device,
                           dtype=torch.float64 if args.rfm_dtype == "float64" else torch.float32,
                           ard_iters=args.ard_iters, ard_lr=args.ard_lr, spd_floor=args.spd_floor,
                           gamma_mode=args.rfm_gamma, ard_ls_bounds=(0.05, args.ard_ls_max), ard_kernel=ard_kernel,
                           matern_ls=args.matern_ls, agop_power=args.agop_power)
        rfm.fit(trace_norm=True)
        M = rfm.M_rfm
        var = float(rfm.output_scale) if ard else 1.0
        model, lik = get_gpy_model(Xtr=train_X, ytr=Yn.flatten(), gamma_=rfm.gamma, var_=var,
                                   no_noise=no_noise if ard else False, M_=M, kernel_type=args.kernel,
                                   trace_norm=True, it=args.gp_iters, matern_ls=args.matern_ls)
        if args.gp_stage == "mle" and name in args.mle_models:
            train_mle(model, lik, train_X, Yn.flatten(), args.mle_iters, args.mle_lr, torch.float64,
                      next(model.parameters()).device)
        info = {"gamma_rfm": float(rfm.gamma), "output_scale_rfm": float(rfm.output_scale)}
    info["noise"] = float(lik.noise.detach().cpu().item())
    try:
        eig = np.linalg.eigvalsh(to_numpy(M))
        info["M_effective_rank"] = float(eig.sum() ** 2 / (eig ** 2).sum())
    except Exception:
        info["M_effective_rank"] = None
    ck = model.covar_module
    if hasattr(ck, "outputscale"):
        info["outputscale"] = float(ck.outputscale.detach().cpu().item())
    base = getattr(ck, "base_kernel", ck)
    if hasattr(base, "gamma"):
        info["gamma"] = float(base.gamma.detach().cpu().item())
    return copy.deepcopy(model.covar_module), copy.deepcopy(model.mean_module), lik, M, info


def free_gpu_memory():
    """Give the cached GPU blocks back (several processes share one GPU), as in the OpenML benchmark."""
    if torch.cuda.is_available():
        gc.collect()
        torch.cuda.empty_cache()


# ----------------------------------------------------------------------------------------------------------
# BO loop (one model)
# ----------------------------------------------------------------------------------------------------------
def run_model(name, problem, args, seed, d, replay_X=None):
    device = args.device
    bounds = torch.stack([torch.full((d,), -args.bound), torch.full((d,), args.bound)]).to(device, torch.double)
    raw_samples = args.raw_samples or min(2048, 64 * d)
    num_restarts = args.num_restarts or min(40, 10 + d // 2)
    if replay_X is not None:  # already done in an earlier run: only feed its queries to the (shared) oracle
        for x in torch.as_tensor(replay_X, dtype=DTYPE, device=device):
            problem(x.unsqueeze(0))
        return None
    no_noise = args.ard_no_noise

    torch.manual_seed(seed); np.random.seed(seed)  # = state of the thesis scripts (RFM re-seeds at every fit)
    train_X, train_Y = problem.first_X.clone(), problem.first_Y.clone()
    yscaler = TorchStandardScaler()
    ys, xs, acq_values, refits = [], [], [], []
    t_fit = t_acq = t_obj = 0.0
    st_kw = {} if args.y_norm == "thesis" else {"outcome_transform": None}
    t_start = time.perf_counter()
    for i in range(args.budget):
        if args.y_norm == "thesis":   # standardise only above 100 points; BoTorch standardises again (default)
            Yn = yscaler.fit_transform(train_Y) if train_Y.shape[0] > 100 else train_Y
        else:                         # always standardise; no second standardisation in BoTorch
            Yn = yscaler.fit_transform(train_Y)

        if i % args.refit_every == 0:
            t0 = time.perf_counter()
            covar_module, mean_module, likelihood, M, info = fit_surrogate(name, train_X, Yn, args, no_noise, device)
            info.update({"iter": i, "n": int(train_X.shape[0]), "time": time.perf_counter() - t0})
            try:
                info["subspace_alignment"] = subspace_alignment(M, problem.M_true, args.rank)
            except Exception as e:  # diagnostics must never stop a run
                info["subspace_alignment"] = None
                print(f"  (diagnostics: {e!r})")
            refits.append(info)
            t_fit += info["time"]
            free_gpu_memory()

        t0 = time.perf_counter()
        gp = SingleTaskGP(train_X=train_X.double(), train_Y=Yn.double(), covar_module=covar_module,
                          mean_module=mean_module, **st_kw)
        gp.likelihood = copy.deepcopy(likelihood)
        gp.eval(); gp.likelihood.eval()
        lei = LogExpectedImprovement(gp, best_f=torch.max(Yn), maximize=True)
        new_x, acq_value = optimize_acqf(acq_function=lei, bounds=bounds, q=1, num_restarts=num_restarts,
                                         raw_samples=raw_samples, options={"maxiter": args.acq_maxiter})
        t1 = time.perf_counter()
        t_acq += t1 - t0
        new_x = new_x.detach().to(device=device, dtype=DTYPE)
        new_y = problem(new_x)
        t_obj += time.perf_counter() - t1

        train_X = torch.cat([train_X, new_x])
        train_Y = torch.cat([train_Y, new_y])
        ys.append(float(new_y.detach().squeeze()))
        xs.append(new_x.squeeze(0).cpu().numpy())
        acq_values.append(float(acq_value.item()))
        if (i + 1) % args.print_every == 0 or i + 1 == args.budget:
            el = time.perf_counter() - t_start
            print(f"  [{name} d={d} seed={seed}] it {i + 1}/{args.budget}  best y {max(ys):.4f}  "
                  f"{el:.0f} s (fit {t_fit:.0f}, acq {t_acq:.0f}, oracle {t_obj:.0f})", flush=True)

    free_gpu_memory()
    return {"y": ys, "y0": float(problem.first_Y.squeeze()), "acq_value": acq_values, "refits": refits,
            "time": {"total": time.perf_counter() - t_start, "fit": t_fit, "acq": t_acq, "objective": t_obj},
            "X": np.stack(xs)}


# ----------------------------------------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------------------------------------
class Tee:
    def __init__(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.file = open(path, "a", buffering=1)
        self.stdout = sys.stdout

    def write(self, text):
        self.stdout.write(text)
        self.file.write(text)

    def flush(self):
        self.stdout.flush()
        self.file.flush()


def parse_ints(s):
    out = []
    for part in str(s).split(","):
        if "-" in part:
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1))
        elif part:
            out.append(int(part))
    return out


def git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=HERE,
                                       stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return None


def method_config(args, problem):
    """Options that define the experiment (stored in the JSON, checked when a case is resumed)."""
    keys = ["kernel", "gp_stage", "mle_models", "budget", "refit_every", "rank", "bound", "rfm_backend", "rfm_dtype", "rfm_iters",
            "lam", "ard_lr", "ard_iters", "spd_floor", "rfm_gamma", "ard_ls_max", "ard_kernel", "ard_no_noise", "gp_iters",
            "gp_ard_iters", "mle_iters", "mle_lr", "y_norm", "acq_maxiter", "raw_samples", "num_restarts", "device"]
    cfg = {"problem": problem, **{k: getattr(args, k) for k in keys}}
    cfg["max_cholesky_size"] = args.max_cholesky_size
    # 2026-12-16: always explicit (defaults changed), plus the kernel actually used by the ARD step and the code revision
    cfg["matern_ls"] = args.matern_ls
    cfg["ard_fit_kernel"] = ard_fit_kernel(args)
    cfg["code_rev"] = CODE_REV
    if args.agop_power != 1.0:  # only when used: older files stay comparable
        cfg["agop_power"] = args.agop_power
    if args.gp_ard_lr != 0.01:  # only when used: older files stay comparable
        cfg["gp_ard_lr"] = args.gp_ard_lr
    if problem == "gp_sample":
        cfg["regret_grid"] = args.regret_grid
        cfg["oracle"] = args.oracle
        cfg["oracle_device"] = args.oracle_device
    return cfg


def rerun_case(args, prob, d, seed, old, json_path, npz_path):
    """--rerun_models (deterministic only): recompute some models inside a complete case and keep the others. The models
    of a deterministic case are independent (same function and first point, nothing shared); in gp_sample the oracle is
    shared, so a model cannot be recomputed alone."""
    if prob != "deterministic":
        print(f"[skip] {json_path}: --rerun_models only for deterministic (gp_sample: rerun the whole case)")
        return
    if old is None or not old.get("complete"):
        print(f"[skip] {json_path}: --rerun_models needs a complete case")
        return
    X_all = dict(np.load(npz_path)) if npz_path.exists() else {}
    problem = DeterministicProblem(d, seed, args.rank, args.bound, args.device)
    for name in [m for m in old["models"] if m in args.rerun_models]:
        print(f"[rerun] {prob} d={d} seed={seed} {name} kernel={args.kernel} tag={args.tag!r}", flush=True)
        out = run_model(name, problem, args, seed, d)
        X_all[name] = out.pop("X")
        old["results"][name] = out
        old.setdefault("reruns", []).append({"model": name, "commit": git_commit(),
                                             "date": datetime.datetime.now().isoformat(timespec="seconds")})
        np.savez_compressed(npz_path, **X_all)
        json_path.write_text(json.dumps(old))
    print(f"[saved] {json_path}  (rerun: {', '.join(args.rerun_models)})", flush=True)


def build_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--problems", nargs="+", default=["gp_sample", "deterministic"],
                   choices=["gp_sample", "deterministic"])
    p.add_argument("--dims", default="10,30,50", help="e.g. '10,30,50'")
    p.add_argument("--seeds", default="0-4", help="e.g. '0-4' or '0,3,7'")
    p.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    p.add_argument("--kernel", default="MahalanobisLaplace", choices=KERNELS)
    p.add_argument("--gp_stage", default="thesis", choices=["thesis", "mle"],
                   help="GP-RFM models. thesis: M, gamma, output scale from the RFM step, only the noise is learned; "
                        "mle: gamma, output scale and noise then fitted by maximum likelihood")
    p.add_argument("--mle_models", nargs="+", default=["GP-RFM", "GP-RFM-ARD-each-it"],
                   choices=["GP-RFM", "GP-RFM-ARD-each-it"],
                   help="models to which --gp_stage mle applies (final OpenML configuration: GP-RFM only)")
    p.add_argument("--budget", type=int, default=500)
    p.add_argument("--refit_every", type=int, default=20)
    p.add_argument("--rank", type=int, default=5)
    p.add_argument("--bound", type=float, default=1.0)
    # RFM / ARD step (same options and defaults as benchmark.py)
    p.add_argument("--rfm_iters", type=int, default=3)
    p.add_argument("--lam", type=float, default=1e-3, help="ridge of the RFM kernel solves")
    p.add_argument("--rfm_backend", default="torch", choices=["torch", "numpy"],
                   help="torch: utils.rfm_torch.RFMTorch (as on OpenML); numpy: utils.RFM (thesis scripts)")
    p.add_argument("--rfm_dtype", default="float64", choices=["float32", "float64"], help="dtype of the torch RFM")
    p.add_argument("--ard_lr", type=float, default=0.001, help="Adam learning rate of the ARD step (train_gp_ARD)")
    p.add_argument("--ard_iters", type=int, default=100, help="max Adam steps of the ARD step (early stopping)")
    p.add_argument("--spd_floor", default="absolute", choices=["absolute", "relative"],
                   help="eigenvalue floor of M: absolute 1e-6/1e-5 (thesis) or relative to the largest (torch only)")
    p.add_argument("--rfm_gamma", default="fixed", choices=["fixed", "median"],
                   help="bandwidth during the RFM iterations: gamma = 1 (thesis) or 1 / median distance (torch only, "
                        "Laplace kernels only)")
    p.add_argument("--ard_ls_max", type=float, default=5.0, help="upper bound of the ARD length-scale (thesis: 5)")
    p.add_argument("--ard_kernel", default="match", choices=["laplace", "match"],
                   help="kernel of the ARD step of GP-RFM-ARD-each-it. match (default, 2026-12-16): the surrogate "
                        "kernel, Laplace (gamma = 1/ls), squared exponential for LaplaceSquared (gamma = 1/ls^2), "
                        "Matern 3/2 for Matern (gamma = sqrt3/ls, as with --matern_ls gamma); laplace: thesis "
                        "(Sec. 4.2), Laplace whatever the surrogate kernel")
    p.add_argument("--agop_power", type=float, default=1.0,
                   help="torch backend: exponent p of the RFM update M <- AGOP^p, in (0, 1]. 1: thesis; 0.5 or 0.25 "
                        "(xRFM) soften the concentration of M on 1-2 directions over the RFM iterations")
    p.add_argument("--matern_ls", default="gamma", choices=["one", "gamma"],
                   help="Matern only: length-scale of the Matern 3/2 in the RFM and in the GP-RFM models. gamma "
                        "(default, 2026-12-16; torch backend): sqrt3 / gamma, gamma from --rfm_gamma / the ARD step; "
                        "one (thesis): 1, gamma unused. The AGOP uses the gradient of the kernel in both cases (since "
                        "2026-12-16). The GP oracle and the GP-ARD baseline are not affected")
    p.add_argument("--ard_no_noise", action="store_true",
                   help="GP-RFM-ARD-each-it: get_gpy_model(no_noise=True), noise initialised at 1e-4 (thesis gp_sample "
                        "script). Default no_noise=False, as on OpenML and in the thesis deterministic script")
    # GP stage
    p.add_argument("--gp_iters", type=int, default=75, help="noise-fitting iterations in get_gpy_model")
    p.add_argument("--gp_ard_iters", type=int, default=250, help="Adam steps of the GP-ARD baseline")
    p.add_argument("--gp_ard_lr", type=float, default=0.01, help="Adam learning rate of the GP-ARD baseline (thesis 0.01)")
    p.add_argument("--mle_iters", type=int, default=250)
    p.add_argument("--mle_lr", type=float, default=0.01)
    # targets, acquisition, regret
    p.add_argument("--y_norm", choices=["always", "thesis"], default="always",
                   help="always (default, decided 2026-12-14): y standardised by us at every iteration and BoTorch's "
                        "Standardize disabled, hyper-parameters and posterior on the same scale (as on OpenML); "
                        "thesis: y standardised only with > 100 points, and BoTorch standardises again")
    p.add_argument("--acq_maxiter", type=int, default=40)
    p.add_argument("--raw_samples", type=int, default=None, help="default min(2048, 64 d)")
    p.add_argument("--num_restarts", type=int, default=None, help="default min(40, 10 + d // 2)")
    p.add_argument("--oracle", choices=["incremental", "exact"], default="incremental",
                   help="gp_sample: GP oracle. incremental (default): utils.IncrementalGPOracle, Cholesky factor updated "
                        "one row per query, O(n^2) per point (same values up to round-off, ~1e-6); exact: GPOracle of "
                        "the thesis, two n x n solves per point (O(n^3)), slow above ~2000 points")
    p.add_argument("--oracle_device", default="cpu",
                   help="gp_sample: device of the GP oracle (default cpu, also with --device cuda; the thesis script "
                        "used the GPU when available: use --oracle_device cuda only to reproduce that)")
    p.add_argument("--max_cholesky_size", type=int, default=10000,
                   help="gpytorch.settings.max_cholesky_size: exact Cholesky up to this n (GPyTorch default 800: above "
                        "it, iterative CG/Lanczos approximations). No effect with n <= 800")
    p.add_argument("--regret_grid", choices=["thesis", "box"], default="thesis",
                   help="gp_sample: random grid used to estimate the maximum of the sample path. thesis: 5000 points "
                        "moving only the coordinates of the rank-5 eigenvalues before the rotation; box: uniform in "
                        "[-1, 1]^d")
    # run
    p.add_argument("--device", default="cpu", help="device of the data, the GP oracle and the torch RFM")
    p.add_argument("--threads", type=int, default=None, help="torch.set_num_threads")
    p.add_argument("--tag", default="", help="label appended to file names (e.g. 'v2')")
    p.add_argument("--out_dir", default=str(HERE / "results"))
    p.add_argument("--log_dir", default=str(HERE / "logs"), help="console output is also written here")
    p.add_argument("--print_every", type=int, default=50)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--rerun_models", nargs="+", default=None, choices=list(MODELS),
                   help="deterministic only: recompute these models in existing complete cases (same tag and options), "
                        "keeping the other models; the JSON records the reruns under 'reruns'")
    return p


def main():
    p = build_parser()
    args = p.parse_args()

    if args.rfm_backend == "numpy" and (args.spd_floor, args.rfm_gamma) != ("absolute", "fixed"):
        p.error("--spd_floor/--rfm_gamma need --rfm_backend torch")
    if args.kernel == "Matern" and args.rfm_gamma == "median" and args.matern_ls != "gamma":
        p.error("--rfm_gamma median with Matern needs --matern_ls gamma (with length-scale 1 gamma is not used)")
    if not 0.0 < args.agop_power <= 1.0:
        p.error("--agop_power must be in (0, 1]")
    if args.agop_power != 1.0 and args.rfm_backend != "torch":
        p.error("--agop_power needs --rfm_backend torch")
    if args.kernel == "Matern" and args.matern_ls == "gamma" and args.rfm_backend != "torch":
        p.error("--matern_ls gamma needs --rfm_backend torch (numpy: --matern_ls one)")
    if args.threads:
        torch.set_num_threads(args.threads)
    gpytorch.settings.max_cholesky_size(args.max_cholesky_size).__enter__()  # for the whole run
    models = [m for m in MODELS if m in args.models]  # canonical order
    tag = f"_{args.tag}" if args.tag else ""

    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    sys.stdout = Tee(Path(args.log_dir) / f"run_bo_{args.kernel}{tag}_{stamp}.log")
    print(f"run_bo {stamp}  commit {git_commit()}  host {platform.node()}  torch {torch.__version__}  "
          f"cuda {torch.cuda.is_available()}")
    print("command:", " ".join(sys.argv))
    print(f"models {models}  options {vars(args)}", flush=True)

    for prob in args.problems:
        for d in parse_ints(args.dims):
            out_dir = Path(args.out_dir) / prob / f"d{d}"
            out_dir.mkdir(parents=True, exist_ok=True)
            for seed in parse_ints(args.seeds):
                cfg = method_config(args, prob)
                stem = out_dir / f"{args.kernel}{tag}_seed{seed}"
                json_path, npz_path = stem.with_suffix(".json"), stem.with_suffix(".npz")
                old = json.loads(json_path.read_text()) if json_path.exists() and not args.overwrite else None
                if old is not None and old["config"] != cfg:
                    print(f"[skip] {json_path}: existing file with a different configuration (use another --tag or "
                          f"--overwrite)")
                    continue
                if old is not None and old["models"] != models:
                    print(f"[skip] {json_path}: existing file with models {old['models']} (requested {models})")
                    continue
                if args.rerun_models:
                    rerun_case(args, prob, d, seed, old, json_path, npz_path)
                    continue
                if old is not None and old.get("complete"):
                    print(f"[done] {json_path}")
                    continue
                old_X = dict(np.load(npz_path)) if old is not None and npz_path.exists() else {}

                result = old or {"problem": prob, "d": d, "seed": seed, "kernel": args.kernel,
                                 "gp_stage": args.gp_stage, "tag": args.tag, "models": models, "config": cfg,
                                 "results": {}}
                result.update({"commit": git_commit(), "complete": False})
                X_all = dict(old_X)
                try:
                    t_case = time.perf_counter()
                    problem = (GPSampleProblem(d, seed, args.rank, args.kernel, args.device, args.oracle,
                                           args.oracle_device) if prob == "gp_sample"
                               else DeterministicProblem(d, seed, args.rank, args.bound, args.device))
                    for name in models:
                        if name in result["results"] and name in old_X:
                            print(f"[resume] {json_path.name} {name}: done, replaying its queries")
                            run_model(name, problem, args, seed, d, replay_X=old_X[name])
                            continue
                        print(f"[run] {prob} d={d} seed={seed} {name} kernel={args.kernel} gp_stage={args.gp_stage} "
                              f"tag={args.tag!r}", flush=True)
                        out = run_model(name, problem, args, seed, d)
                        X_all[name] = out.pop("X")
                        result["results"][name] = out
                        np.savez_compressed(npz_path, **X_all)
                        json_path.write_text(json.dumps(result))
                    result["reference_max"] = problem.reference_max(args.regret_grid)
                    result["reference_max_observed"] = max([result["results"][m]["y0"] for m in models] +
                                                           [max(result["results"][m]["y"]) for m in models])
                    result["complete"] = True
                    result["time_case"] = time.perf_counter() - t_case
                    json_path.write_text(json.dumps(result))
                    print(f"[saved] {json_path}  reference max {result['reference_max']:.4f}  "
                          f"({result['time_case'] / 60:.1f} min)", flush=True)
                except Exception:
                    err = traceback.format_exc()
                    print(f"[error] {prob} d={d} seed={seed}\n{err}", flush=True)
                    err_dir = Path(args.out_dir) / "errors"
                    err_dir.mkdir(parents=True, exist_ok=True)
                    (err_dir / (stem.name + f"_{prob}_d{d}.txt")).write_text(err)


if __name__ == "__main__":
    main()