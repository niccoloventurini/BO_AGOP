"""
Regression experiments of the thesis (Sec. 5.3-5.4 / 6.1), one parametrised script for both data-generating processes.
Options, names and defaults follow src/BO/run_bo.py and src/Open_ML_Dataset/benchmark.py.

Replaces src/RFM_behaviour/NLL_preproc_low_rank_3_models.py (problem `gp_sample`) and
src/RFM_behaviour/NLL_preproc_low_rank_deterministic_3_models.py (problem `deterministic`). With
`--data thesis --x_norm standardize --eval thesis --rfm_backend numpy --ard_kernel laplace --matern_ls one
--max_cholesky_size 800` the numbers are exactly those of the two scripts (run with the current src/utils): see
src/RFM_behaviour/test_run_regression_equivalence.py.

Protocol: for every (problem, d, seed) and every training size n in --n_list, the three models are fitted on n training
points and evaluated on --n_test test points (RMSE and Gaussian NLL of the predictive distribution with noise, in the
original scale of y; also on the training points). Models (same names as run_bo.py and the OpenML benchmark):

  GP-ARD              baseline: diagonal metric, all hyper-parameters by Adam (utils.train_gp)
  GP-RFM              metric M from RFM/AGOP (T=3, tr(M)=d), gamma from --rfm_gamma, output scale 1, noise learned
  GP-RFM-ARD-each-it  eigenvalues of M re-scaled by a GP-ARD fit after every RFM iteration
  --gp_stage mle      GP-RFM models in --mle_models: gamma, output scale and noise then fitted by MLE (train_mle)

Problems (--problems, one or both), rank --rank (5) relevant directions:
  gp_sample      y = f(x), f a draw from a GP with a rotated metric of rank 5, kernel = --kernel (gamma 1, variance 1)
  deterministic  y = exp(-||A x||^2 / 2), A rotated PSD of rank 5 (same function as run_bo.py for the same d, seed)
Data design (--data):
  thesis   as the thesis scripts: the data are generated again for every n. gp_sample: utils.create_synth_joint draws
           the training inputs, the test inputs, then the length-scales and the rotation, so that the function (M) and
           the test set change with n; deterministic: A fixed per seed, test set drawn after the training set (changes
           with n). Training inputs are nested in both.
  nested   one function and one test set per (d, seed), nested training sets (the first n points of one pool).
           gp_sample: the metric M of the GP oracle of run_bo.py (same d, seed and kernel), function values drawn
           jointly on [test; pool] by a Cholesky factor, so that the values of the first n pool points do not depend on
           max(n_list); deterministic: the A of the thesis / run_bo.py. Test and pool inputs from independent streams.
Inputs (--x_norm): 'standardize' (thesis: mean / std of the training points) or 'none' (raw x in [-1, 1]^d, as in the
BO). Targets are always standardised on the training points (thesis), metrics are in the original scale.
Evaluation (--eval): 'float64' (default): models and predictions in float64, no test point removed, number of
non-finite predictive variances stored; also 95 % coverage and interval length. 'thesis': float32 predictions and the
thesis rule (points whose GP-RFM-ARD-each-it std is NaN are removed for all models, 1e-3 jitter on their covariance).

Output: one JSON per (problem, d, kernel, tag, seed) with all the n and models, in
--out_dir/<problem>/d<d>/<kernel>[_<tag>]_seed<s>.json, written after every n (an interrupted case is resumed: the n
already done are skipped; n can be added later with the same options). The configuration is stored in the JSON and
checked on resume. Console output also in --log_dir. Figures and tables: src/RFM_behaviour/plot_regression.py.

Defaults = thesis for everything that changes the method, as in run_bo.py: the bug fixes of 2026-12-16 are defaults
(--ard_kernel match, --matern_ls gamma), and so are the numerical fixes (--eval float64, --max_cholesky_size 10000,
--rfm_backend torch float64 as on OpenML). Options that change the method: --data, --x_norm, --ard_lr, --ard_iters,
--spd_floor, --rfm_gamma, --ard_ls_max, --gp_stage (--mle_models, --mle_iters, --mle_lr), --agop_power.

Examples (from the repository root):
  uv run python src/RFM_behaviour/run_regression.py --problems deterministic --dims 10 --seeds 0 --n_list 50,200
  uv run python src/RFM_behaviour/run_regression.py --data nested --x_norm none --ard_lr 0.05 --spd_floor relative \
      --rfm_gamma median --ard_ls_max 50 --gp_stage mle --mle_models GP-RFM --mle_iters 500 --mle_lr 0.05 --tag r_mle500
"""

from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
import datetime
import gc
import json
import math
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
from torch.distributions import MultivariateNormal

from utils import (GPOracle, RFM, K_mah, TorchStandardScaler, create_synth_joint, get_gpy_model,
                   low_rank_deterministic_test, train_gp)
from utils.gp_fit import train_mle
from utils.rfm_torch import RFMTorch

warnings.filterwarnings("ignore", category=gpytorch.utils.warnings.GPInputWarning)
warnings.filterwarnings("ignore", message="optimizer contains a parameter group with duplicate parameters")

HERE = Path(__file__).resolve().parent
MODELS = ["GP-ARD", "GP-RFM", "GP-RFM-ARD-each-it"]  # canonical order (= order of the thesis scripts)
KERNELS = ["MahalanobisLaplace", "LaplaceSquared", "Matern"]
N_THESIS = "20,30,40,50,75,100,125,150,200,250,300,500,700,900,1000"
ARD_MATCH = {"MahalanobisLaplace": "laplace", "LaplaceSquared": "squared", "Matern": "matern"}
CODE_REV = "2026-12-16"  # same code revision of src/utils as run_bo.py (Matern / SE fixes)
DTYPE = torch.float32    # data dtype of the GP-ARD baseline in the thesis scripts


# ----------------------------------------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------------------------------------
def low_rank_indices(d, rank, seed):
    """Directions without signal: as the thesis scripts and run_bo.py (torch.randperm with a seeded CPU generator)."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    return torch.randperm(d, generator=gen)[:int(d - rank)].tolist()


def deterministic_A(d, rank, seed):
    """A of the thesis deterministic script and of run_bo.DeterministicProblem (same random stream)."""
    rng = np.random.default_rng(seed)
    idx = low_rank_indices(d, rank, seed)
    ls = np.exp(rng.uniform(np.log(0.3), np.log(2.0), size=d))
    w = 1 / (ls ** 2)
    w[idx] = 0
    A_rot, _ = np.linalg.qr(rng.standard_normal((d, d)))
    return A_rot.T @ np.diag(w) @ A_rot


def deterministic_f(X, A, sigma=1.0):
    z = X @ A.T
    return np.exp(-(np.linalg.norm(z, axis=1) ** 2) / (2 * sigma ** 2))


def oracle_metric(d, rank, seed, kernel):
    """Metric M of the GP oracle of run_bo.py (GPSampleProblem) for the same (d, seed, kernel)."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    oracle = GPOracle(X_prior=None, y_prior=None, g_oracle=g, d=d, device="cpu", dtype=DTYPE, force_zeros=None,
                      kernel=kernel, low_rank=low_rank_indices(d, rank, seed))
    return oracle.M.detach().cpu().numpy().astype(np.float64)


def true_kernel(X1, X2, M, kernel):
    """Kernel of the data-generating GP (gamma 1, variance 1), float64. Laplace / SE: utils.K_mah (as
    create_synth_joint); Matern 3/2 with length-scale 1 on x sqrt(M) (as the oracle, in float64)."""
    if kernel == "MahalanobisLaplace":
        return K_mah(X1=X1, X2=X2, M=M, gamma=1.0, var=1.0)
    if kernel == "LaplaceSquared":
        return K_mah(X1=X1, X2=X2, M=M, gamma=1.0, var=1.0, squared=True)
    w, V = np.linalg.eigh(0.5 * (M + M.T))
    S = V @ np.diag(np.sqrt(np.clip(w, 1e-8, None))) @ V.T
    diff = (X1 @ S)[:, None, :] - (X2 @ S)[None, :, :]
    r = np.sqrt(np.maximum((diff ** 2).sum(-1), 0.0)) * math.sqrt(3.0)
    return (1.0 + r) * np.exp(-r)


def chol_jitter(K, jitter=1e-6, tries=5):
    K = 0.5 * (K + K.T)
    for _ in range(tries):
        try:
            return np.linalg.cholesky(K + jitter * np.eye(len(K))), jitter
        except np.linalg.LinAlgError:
            jitter *= 10
    raise np.linalg.LinAlgError("kernel matrix not positive definite even with jitter")


class Dataset:
    """Data of one (problem, d, seed). get(n) -> X_train, y_train, X_test, y_test, reference RMSE of the true
    posterior mean (gp_sample) or None, M_true."""

    def __init__(self, problem, design, d, seed, rank, kernel, n_test, n_max):
        self.problem, self.design, self.d, self.seed, self.rank = problem, design, d, seed, rank
        self.kernel, self.n_test = kernel, n_test
        self.low_rank = low_rank_indices(d, rank, seed)
        if problem == "deterministic":
            self.A = deterministic_A(d, rank, seed)
            self.M_true = self.A
        if design == "nested":
            ss = np.random.SeedSequence([seed, d, 20261218])
            s_test, s_pool, s_z = [np.random.default_rng(s) for s in ss.spawn(3)]
            self.X_test = s_test.uniform(-1, 1, size=(n_test, d))
            self.X_pool = s_pool.uniform(-1, 1, size=(n_max, d))
            if problem == "deterministic":
                self.y_test, self.y_pool = deterministic_f(self.X_test, self.A), deterministic_f(self.X_pool, self.A)
            else:
                self.M_true = oracle_metric(d, rank, seed, kernel)
                X_all = np.vstack([self.X_test, self.X_pool])  # test first: the pool prefixes do not depend on n_max
                L, self.jitter = chol_jitter(true_kernel(X_all, X_all, self.M_true, kernel))
                f = L @ s_z.standard_normal(len(X_all))
                self.y_test, self.y_pool = f[:n_test], f[n_test:]

    def get(self, n):
        if self.design == "nested":
            Xtr, ytr = self.X_pool[:n], self.y_pool[:n]
            ref = None
            if self.problem == "gp_sample":  # RMSE of the posterior mean of the true GP (thesis: "Real K")
                Ktr = true_kernel(Xtr, Xtr, self.M_true, self.kernel) + self.jitter * np.eye(n)
                Kte = true_kernel(self.X_test, Xtr, self.M_true, self.kernel)
                mu = Kte @ np.linalg.solve(Ktr, ytr)
                ref = float(np.sqrt(np.mean((mu - self.y_test) ** 2)))
            return Xtr, ytr, self.X_test, self.y_test, ref, self.M_true
        if self.problem == "gp_sample":  # thesis: everything drawn again for every n
            Xtr, ytr, Xte, yte, M_true, mu_te, _, _ = create_synth_joint(
                n=n, d=self.d, m_test=self.n_test, gamma=1, var=1.0, rotate=True, seed=self.seed, force_zeros=None,
                kernel_type=self.kernel, isotropic=False, low_rank=self.low_rank)
            ref = torch.sqrt(torch.mean((torch.tensor(mu_te, dtype=torch.float64)
                                         - torch.tensor(yte, dtype=torch.float64)) ** 2)).item()
            return Xtr, ytr, Xte, yte, ref, M_true
        Xtr, ytr, Xte, yte = low_rank_deterministic_test(n=n, d=self.d, rank=self.rank, n_test=self.n_test, A=self.A,
                                                         seed=self.seed, sigma=1, b=1)
        return Xtr, ytr, Xte, yte, None, self.M_true


# ----------------------------------------------------------------------------------------------------------
# Models (same calls as the thesis scripts and run_bo.fit_surrogate)
# ----------------------------------------------------------------------------------------------------------
def ard_fit_kernel(args):
    return ARD_MATCH[args.kernel] if args.ard_kernel == "match" else "laplace"


def to_numpy(M):
    if torch.is_tensor(M):
        M = M.detach().cpu().numpy()
    return np.asarray(M, dtype=np.float64)


def subspace_alignment(M, M_true, r):
    """||U_true^T U||_F^2 / r, U, U_true top-r eigenvectors (1 = subspace recovered, r/d = random)."""
    M = to_numpy(M)
    U = np.linalg.eigh(0.5 * (M + M.T))[1][:, -r:]
    U_true = np.linalg.eigh(0.5 * (M_true + M_true.T))[1][:, -r:]
    return float(np.linalg.norm(U_true.T @ U) ** 2 / r)


def fit_model(name, X, y, args):
    """X, y: standardised float64 numpy arrays. Returns model, likelihood, metric M, diagnostics."""
    if name == "GP-ARD":
        model, lik, _, _, M, gamma, *_ = train_gp(
            T=args.gp_ard_iters, X_train=torch.tensor(X, dtype=DTYPE), y_train=torch.tensor(y, dtype=DTYPE),
            X_test=None, y_test=None, full_metric=False, trace_norm=True, kernel_type=args.kernel, lr=args.gp_ard_lr)
        info = {"gamma": None if gamma is None else float(gamma)}
        if M is None or np.ndim(M) < 2:  # Matern: metric = diag(1 / lengthscale^2)
            ls = model.covar_module.base_kernel.lengthscale.detach().cpu().numpy().ravel()
            M = np.diag(1.0 / ls ** 2) if ls.size == X.shape[1] else np.eye(X.shape[1]) / ls[0] ** 2
    else:
        ard = name == "GP-RFM-ARD-each-it"
        if args.rfm_backend == "numpy":  # thesis: each_iter=False without ARD (no effect), True with ARD
            rfm = RFM(X_train=X, y_train=y, T=args.rfm_iters, norm_control=False, gamma=1.0, eps=1e-3, lam=args.lam,
                      ARD=ard, each_iter=ard, kernel_type=args.kernel, ard_iters=args.ard_iters, ard_lr=args.ard_lr,
                      ard_ls_bounds=(0.05, args.ard_ls_max), ard_kernel=ard_fit_kernel(args))
        else:
            rfm = RFMTorch(X, y, T=args.rfm_iters, gamma=1.0, lam=args.lam, ARD=ard, each_iter=True,
                           kernel_type=args.kernel, device=args.device,
                           dtype=torch.float64 if args.rfm_dtype == "float64" else torch.float32,
                           ard_iters=args.ard_iters, ard_lr=args.ard_lr, spd_floor=args.spd_floor,
                           gamma_mode=args.rfm_gamma, ard_ls_bounds=(0.05, args.ard_ls_max),
                           ard_kernel=ard_fit_kernel(args), matern_ls=args.matern_ls, agop_power=args.agop_power)
        rfm.fit(trace_norm=True)
        M = rfm.M_rfm
        var = float(rfm.output_scale) if ard else 1.0
        model, lik = get_gpy_model(Xtr=X, ytr=y, gamma_=rfm.gamma, var_=var, no_noise=False, M_=M,
                                   trace_norm=True, kernel_type=args.kernel, it=args.gp_iters, matern_ls=args.matern_ls)
        info = {"gamma_rfm": float(rfm.gamma), "output_scale_rfm": float(rfm.output_scale)}
        steps = [dg for dg in getattr(rfm, "diagnostics", []) if isinstance(dg, dict) and "ard_steps" in dg]
        if steps:  # torch backend: Adam steps of every ARD fit and whether it stopped at the limit --ard_iters
            info["ard_steps"] = [dg["ard_steps"] for dg in steps]
            info["ard_hit_limit"] = int(sum(not dg["ard_early_stop"] for dg in steps))
        if args.gp_stage == "mle" and name in args.mle_models:
            dev = next(model.parameters()).device
            info["mle_loss"] = train_mle(model, lik, X, y, args.mle_iters, args.mle_lr, torch.float64, dev)
    return model, lik, M, info


def hparams(model, lik):
    info = {"noise": float(lik.noise.detach().cpu().item())}
    ck = model.covar_module
    if hasattr(ck, "outputscale"):
        info["outputscale"] = float(ck.outputscale.detach().cpu().item())
    base = getattr(ck, "base_kernel", ck)
    if hasattr(base, "gamma"):
        info["gamma"] = float(base.gamma.detach().cpu().item())
    inner = getattr(base, "base_kernel", base)  # Matern: MetricTransformKernel(MaternKernel)
    ls = getattr(inner, "lengthscale", None)
    if ls is not None:
        ls = ls.detach().cpu().numpy().ravel()
        info["lengthscale"] = float(ls[0]) if ls.size == 1 else [float(v) for v in ls]
    return info


# ----------------------------------------------------------------------------------------------------------
# Evaluation
# ----------------------------------------------------------------------------------------------------------
def mask_mvn(mvn, mask, jitter=1e-3):
    """Thesis scripts (unchanged): restrict a MultivariateNormal to the points in mask."""
    idx = mask.nonzero(as_tuple=False).squeeze(-1)
    mean = mvn.loc[idx]
    cov = mvn.covariance_matrix[idx][:, idx]
    cov = 0.5 * (cov + cov.transpose(-1, -2))
    eye = torch.eye(cov.size(-1), dtype=cov.dtype, device=cov.device)
    for _ in range(3):
        try:
            return MultivariateNormal(mean, cov + jitter * eye)
        except ValueError:
            jitter *= 10
    var = cov.diag().clamp_min(1e-6)
    return MultivariateNormal(mean, torch.diag_embed(var))


def evaluate_thesis(fitted, X_train, y_train, X_test, y_test, yscaler, device):
    """Exactly the evaluation of the thesis scripts (float32, NaN rule of GP-RFM-ARD-each-it, diagonal MVN)."""
    dtype = torch.float32
    train_x = torch.tensor(X_train, dtype=dtype).to(device); train_y = torch.tensor(y_train.flatten(), dtype=dtype).to(device)
    test_x = torch.tensor(X_test, dtype=dtype).to(device); test_y = torch.tensor(y_test.flatten(), dtype=dtype).to(device)
    names = list(fitted)
    for m, l in fitted.values():
        m.to(device=device, dtype=dtype); l.to(device=device, dtype=dtype)
        m.eval(); l.eval()
    pred, pred_tr = {}, {}
    out = {name: {} for name in names}
    with torch.no_grad(), gpytorch.settings.fast_pred_var(False), gpytorch.settings.cholesky_jitter(1e-3):
        for name in names:
            m, l = fitted[name]
            pred[name] = l(m(test_x))
        for name in names:
            m, l = fitted[name]
            pred_tr[name] = l(m(train_x))
        key = "GP-RFM-ARD-each-it"
        if key in names:
            nan_tr = torch.isnan(pred_tr[key].stddev).sum().item()
            if nan_tr > 0:
                if nan_tr > train_x.shape[0] * 0.2:
                    raise FloatingPointError("Too many NaN values in pred_y_train_rfm_ard_each_it.stddev, aborting.")
                mask = ~torch.isnan(pred_tr[key].stddev)
                train_x = train_x[mask]; train_y = train_y[mask]
                pred_tr = {k: mask_mvn(v, mask) for k, v in pred_tr.items()}
            nan_te = torch.isnan(pred[key].stddev).sum().item()
            if nan_te > 0:
                if nan_te > test_x.shape[0] * 0.2:
                    raise FloatingPointError("Too many NaN values in pred_rfm_ard_each_it.stddev, aborting.")
                mask_test = ~torch.isnan(pred[key].stddev)
                test_x = test_x[mask_test]; test_y = test_y[mask_test]
                pred = {k: mask_mvn(v, mask_test) for k, v in pred.items()}
            for name in names:
                out[name].update({"nan_removed_train": int(nan_tr), "nan_removed_test": int(nan_te)})
    test_y_un = yscaler.inverse_transform(test_y); train_y_un = yscaler.inverse_transform(train_y)
    for name in names:
        mean_un = yscaler.inverse_transform(pred[name].mean)
        out[name]["rmse"] = torch.sqrt(torch.mean((mean_un - test_y_un) ** 2)).item()
    with torch.no_grad(), gpytorch.settings.fast_pred_var(), gpytorch.settings.cholesky_jitter(1e-3):
        for name in names:
            mean_tr_un = yscaler.inverse_transform(pred_tr[name].mean)
            std_tr = yscaler.inverse_transform_std(pred_tr[name].stddev)
            mvn = torch.distributions.MultivariateNormal(mean_tr_un, torch.diag_embed(std_tr ** 2))
            out[name]["nll_train"] = (-mvn.log_prob(train_y_un) / train_y.shape[0]).item()
            mean_un = yscaler.inverse_transform(pred[name].mean)
            std_te = yscaler.inverse_transform_std(pred[name].stddev)
            mvn = torch.distributions.MultivariateNormal(mean_un, torch.diag_embed(std_te ** 2))
            out[name]["nll"] = (-mvn.log_prob(test_y_un) / test_y.shape[0]).item()
    return out


def gaussian_metrics(mu, var, y):
    """RMSE, mean Gaussian NLL, 95 % coverage and mean 95 % interval length; non-finite or non-positive variances are
    counted and the NLL / coverage computed on the other points."""
    ok = np.isfinite(var) & (var > 0)
    rmse = float(np.sqrt(np.mean((mu - y) ** 2)))
    v, r = var[ok], (y - mu)[ok]
    nll = float(np.mean(0.5 * np.log(2 * np.pi * v) + 0.5 * r ** 2 / v)) if ok.any() else float("nan")
    sd = np.sqrt(v)
    cov = float(np.mean(np.abs(r) <= 1.959964 * sd)) if ok.any() else float("nan")
    il = float(np.mean(2 * 1.959964 * sd)) if ok.any() else float("nan")
    return {"rmse": rmse, "nll": nll, "coverage95": cov, "interval95": il, "n_bad_var": int((~ok).sum())}


def evaluate_float64(fitted, X_train, y_train, X_test, y_test, yscaler, device):
    """All in float64, no point removed. y_* are in the original scale, predictions mapped back with yscaler."""
    mean_, std_ = float(yscaler.mean_), float(yscaler.std_)
    out = {}
    Xtr = torch.as_tensor(X_train, dtype=torch.float64, device=device)
    Xte = torch.as_tensor(X_test, dtype=torch.float64, device=device)
    for name, (m, l) in fitted.items():
        m.to(device=device, dtype=torch.float64); l.to(device=device, dtype=torch.float64)
        m.eval(); l.eval()
        res = {}
        with torch.no_grad(), gpytorch.settings.fast_pred_var(False):
            for tag, Xe, ye in (("", Xte, y_test), ("_train", Xtr, y_train)):
                p = l(m(Xe))
                mu = p.mean.cpu().numpy() * std_ + mean_
                var = p.variance.cpu().numpy() * std_ ** 2
                for k, v in gaussian_metrics(mu, var, np.asarray(ye, dtype=np.float64)).items():
                    res[k + tag] = v
        out[name] = res
    return out


# ----------------------------------------------------------------------------------------------------------
# One (problem, d, seed, n)
# ----------------------------------------------------------------------------------------------------------
def run_n(data, n, models, args):
    X_raw, y_raw, Xte_raw, yte_raw, ref, M_true = data.get(n)
    yscaler = TorchStandardScaler()
    y_train = yscaler.fit_transform(torch.tensor(y_raw, dtype=torch.float64)).numpy()
    if args.x_norm == "standardize":  # thesis
        Xscaler = TorchStandardScaler()
        X_train = Xscaler.fit_transform(torch.tensor(X_raw, dtype=torch.float64)).numpy()
        X_test = Xscaler.transform(torch.tensor(Xte_raw, dtype=torch.float64)).numpy()
    else:
        X_train, X_test = np.asarray(X_raw, dtype=np.float64), np.asarray(Xte_raw, dtype=np.float64)

    fitted, diag = {}, {}
    for name in models:
        t0 = time.perf_counter()
        model, lik, M, info = fit_model(name, X_train, y_train.flatten(), args)
        info.update(hparams(model, lik))
        try:
            eig = np.linalg.eigvalsh(to_numpy(M))
            info["M_effective_rank"] = float(eig.sum() ** 2 / (eig ** 2).sum())
            info["subspace_alignment"] = subspace_alignment(M, M_true, args.rank)
        except Exception as e:  # diagnostics never stop a run
            info["diagnostics_error"] = repr(e)
        info["time_fit"] = time.perf_counter() - t0
        fitted[name], diag[name] = (model, lik), info

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # where utils put the GP models
    t0 = time.perf_counter()
    if args.eval == "thesis":
        y_test_std = yscaler.transform(torch.tensor(yte_raw, dtype=torch.float64)).numpy()
        metrics = evaluate_thesis(fitted, X_train, y_train, X_test, y_test_std, yscaler, device)
    else:
        metrics = evaluate_float64(fitted, X_train, np.asarray(y_raw), X_test, np.asarray(yte_raw), yscaler, device)
    t_eval = time.perf_counter() - t0
    res = {name: {**metrics[name], **diag[name]} for name in models}
    for name in models:
        res[name]["time_eval"] = t_eval / len(models)
    return {"models": res, "rmse_true_posterior": ref}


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
    """Options that define the experiment (stored in the JSON, checked when a case is resumed). n_list is not part of
    it: n can be added to a case later."""
    keys = ["kernel", "data", "x_norm", "eval", "n_test", "rank", "gp_stage", "mle_models", "rfm_backend",
            "rfm_dtype", "rfm_iters", "lam", "ard_lr", "ard_iters", "spd_floor", "rfm_gamma", "ard_ls_max", "ard_kernel",
            "matern_ls", "gp_iters", "gp_ard_iters", "mle_iters", "mle_lr", "max_cholesky_size"]
    cfg = {"problem": problem, **{k: getattr(args, k) for k in keys}}
    cfg["ard_fit_kernel"] = ard_fit_kernel(args)
    cfg["code_rev"] = CODE_REV
    if args.agop_power != 1.0:
        cfg["agop_power"] = args.agop_power
    if args.gp_ard_lr != 0.01:  # only when used: files written before this option stay comparable
        cfg["gp_ard_lr"] = args.gp_ard_lr
    return cfg


def build_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--problems", nargs="+", default=["gp_sample", "deterministic"], choices=["gp_sample", "deterministic"])
    p.add_argument("--dims", default="10,30,50", help="e.g. '5,10,15'")
    p.add_argument("--seeds", default="0-4", help="e.g. '0-4' or '0,3,7'")
    p.add_argument("--n_list", default=N_THESIS, help=f"training sizes (thesis: {N_THESIS})")
    p.add_argument("--n_test", type=int, default=500)
    p.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    p.add_argument("--kernel", default="MahalanobisLaplace", choices=KERNELS)
    p.add_argument("--rank", type=int, default=5)
    # data (default = thesis)
    p.add_argument("--data", default="thesis", choices=["thesis", "nested"],
                   help="thesis: data drawn again for every n (gp_sample: function and test set change with n); nested: "
                        "one function and test set per (d, seed), nested training sets, gp_sample with the metric of "
                        "the BO oracle")
    p.add_argument("--x_norm", default="standardize", choices=["standardize", "none"],
                   help="inputs standardised on the training points (thesis) or raw in [-1, 1]^d (as in the BO)")
    p.add_argument("--eval", default="float64", choices=["float64", "thesis"],
                   help="float64 (default): float64 predictions, no point removed, coverage and interval length; "
                        "thesis: float32 predictions and NaN rule of the thesis scripts")
    # GP stage
    p.add_argument("--gp_stage", default="thesis", choices=["thesis", "mle"],
                   help="GP-RFM models. thesis: only the noise is learned; mle: gamma, output scale and noise by MLE")
    p.add_argument("--mle_models", nargs="+", default=["GP-RFM", "GP-RFM-ARD-each-it"],
                   choices=["GP-RFM", "GP-RFM-ARD-each-it"])
    p.add_argument("--mle_iters", type=int, default=250)
    p.add_argument("--mle_lr", type=float, default=0.01)
    p.add_argument("--gp_iters", type=int, default=75, help="noise-fitting iterations in get_gpy_model")
    p.add_argument("--gp_ard_iters", type=int, default=250, help="Adam steps of the GP-ARD baseline")
    p.add_argument("--gp_ard_lr", type=float, default=0.01, help="Adam learning rate of the GP-ARD baseline (thesis 0.01)")
    # RFM / ARD step (same options and defaults as run_bo.py)
    p.add_argument("--rfm_iters", type=int, default=3)
    p.add_argument("--lam", type=float, default=1e-3, help="ridge of the RFM kernel solves")
    p.add_argument("--rfm_backend", default="torch", choices=["torch", "numpy"],
                   help="torch: utils.rfm_torch.RFMTorch (as on OpenML and in the BO); numpy: utils.RFM (thesis)")
    p.add_argument("--rfm_dtype", default="float64", choices=["float32", "float64"])
    p.add_argument("--ard_lr", type=float, default=0.001)
    p.add_argument("--ard_iters", type=int, default=100)
    p.add_argument("--spd_floor", default="absolute", choices=["absolute", "relative"])
    p.add_argument("--rfm_gamma", default="fixed", choices=["fixed", "median"])
    p.add_argument("--ard_ls_max", type=float, default=5.0)
    p.add_argument("--ard_kernel", default="match", choices=["laplace", "match"],
                   help="kernel of the ARD step: the surrogate kernel (default, 2026-12-16) or Laplace (thesis)")
    p.add_argument("--matern_ls", default="gamma", choices=["one", "gamma"],
                   help="Matern length-scale in RFM and GP-RFM models: sqrt3/gamma (default) or 1 (thesis)")
    p.add_argument("--agop_power", type=float, default=1.0)
    # numerics / run
    p.add_argument("--max_cholesky_size", type=int, default=10000,
                   help="exact Cholesky up to this n (GPyTorch default 800: CG/Lanczos above it, as in the thesis)")
    p.add_argument("--device", default=None, help="device of the torch RFM (default: cuda if available). The GP "
                   "models of src/utils always use cuda when available: CUDA_VISIBLE_DEVICES= for a CPU run")
    p.add_argument("--threads", type=int, default=None)
    p.add_argument("--tag", default="")
    p.add_argument("--out_dir", default=str(HERE / "results"))
    p.add_argument("--log_dir", default=str(HERE / "logs"))
    p.add_argument("--overwrite", action="store_true")
    return p


def main():
    p = build_parser()
    args = p.parse_args()
    if args.rfm_backend == "numpy" and (args.spd_floor, args.rfm_gamma, args.agop_power) != ("absolute", "fixed", 1.0):
        p.error("--spd_floor/--rfm_gamma/--agop_power need --rfm_backend torch")
    if args.kernel == "Matern" and args.rfm_gamma == "median" and args.matern_ls != "gamma":
        p.error("--rfm_gamma median with Matern needs --matern_ls gamma")
    if args.kernel == "Matern" and args.matern_ls == "gamma" and args.rfm_backend != "torch":
        p.error("--matern_ls gamma needs --rfm_backend torch (numpy: --matern_ls one)")
    if not 0.0 < args.agop_power <= 1.0:
        p.error("--agop_power must be in (0, 1]")
    if args.threads:
        torch.set_num_threads(args.threads)
    args.device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    gpytorch.settings.max_cholesky_size(args.max_cholesky_size).__enter__()
    models = [m for m in MODELS if m in args.models]
    n_list = sorted(set(parse_ints(args.n_list)))
    tag = f"_{args.tag}" if args.tag else ""

    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    sys.stdout = Tee(Path(args.log_dir) / f"run_regression_{args.kernel}{tag}_{stamp}.log")
    print(f"run_regression {stamp}  commit {git_commit()}  host {platform.node()}  torch {torch.__version__}  "
          f"cuda {torch.cuda.is_available()}")
    print("command:", " ".join(sys.argv))
    print(f"models {models}  n {n_list}  options {vars(args)}", flush=True)

    for prob in args.problems:
        for d in parse_ints(args.dims):
            out_dir = Path(args.out_dir) / prob / f"d{d}"
            out_dir.mkdir(parents=True, exist_ok=True)
            for seed in parse_ints(args.seeds):
                cfg = method_config(args, prob)
                path = out_dir / f"{args.kernel}{tag}_seed{seed}.json"
                old = json.loads(path.read_text()) if path.exists() and not args.overwrite else None
                if old is not None and old["config"] != cfg:
                    print(f"[skip] {path}: existing file with a different configuration (use another --tag or --overwrite)")
                    continue
                if old is not None and old["models"] != models:
                    print(f"[skip] {path}: existing file with models {old['models']} (requested {models})")
                    continue
                result = old or {"problem": prob, "d": d, "seed": seed, "kernel": args.kernel, "tag": args.tag,
                                 "models": models, "config": cfg, "results": {}, "rmse_true_posterior": {}}
                todo = [n for n in n_list if str(n) not in result["results"]]
                if not todo:
                    print(f"[done] {path}")
                    continue
                result.update({"commit": git_commit(), "n_list": sorted(set(n_list) | {int(k) for k in result["results"]})})
                try:
                    t_case = time.perf_counter()
                    torch.manual_seed(seed); np.random.seed(seed)  # = thesis scripts (start of every seed)
                    data = Dataset(prob, args.data, d, seed, args.rank, args.kernel, args.n_test, max(n_list))
                    for n in todo:
                        t0 = time.perf_counter()
                        out = run_n(data, n, models, args)
                        result["results"][str(n)] = out["models"]
                        result["rmse_true_posterior"][str(n)] = out["rmse_true_posterior"]
                        result["complete"] = all(str(k) in result["results"] for k in result["n_list"])
                        path.write_text(json.dumps(result))
                        msg = "  ".join(f"{m.replace('GP-RFM-ARD-each-it', 'each-it')} {out['models'][m]['rmse']:.4f}"
                                        f"/{out['models'][m]['nll']:.3f}" for m in models)
                        print(f"  [{prob} {args.kernel} d={d} seed={seed}] n={n:5d}  RMSE/NLL  {msg}  "
                              f"({time.perf_counter() - t0:.1f} s)", flush=True)
                        if torch.cuda.is_available():
                            gc.collect(); torch.cuda.empty_cache()
                    result["time_case"] = result.get("time_case", 0.0) + time.perf_counter() - t_case
                    path.write_text(json.dumps(result))
                    print(f"[saved] {path}  ({(time.perf_counter() - t_case) / 60:.1f} min)", flush=True)
                except Exception:
                    err = traceback.format_exc()
                    print(f"[error] {prob} d={d} seed={seed}\n{err}", flush=True)
                    err_dir = Path(args.out_dir) / "errors"
                    err_dir.mkdir(parents=True, exist_ok=True)
                    (err_dir / f"{prob}_d{d}_{args.kernel}{tag}_seed{seed}.txt").write_text(err)


if __name__ == "__main__":
    main()