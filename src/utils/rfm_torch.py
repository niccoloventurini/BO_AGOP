"""
PyTorch (CPU/GPU) implementation of the RFM metric learning in RFM_class.train_rfm.

Same algorithm, same constants and same interface as utils.RFM (attributes M_rfm, gamma, output_scale, alpha,
list_rmse), so it can be swapped in wherever only these outputs are needed (e.g. the OpenML benchmark).
The numpy implementation in RFM_class.py stays the reference used for the thesis results.

Covered: kernels 'MahalanobisLaplace', 'LaplaceSquared', 'Matern' (nu = 1.5), trace normalisation, the ARD
refinement (each iteration or once at the end, via RFM_class.train_gp_ARD), the SPD safeguards.
Not covered (diagnostics of the synthetic experiments): K_true / X_full, alignf, M_true, X_val / y_val,
norm_control, baseline.

Numerics: with dtype=torch.float64 the results agree with the numpy version up to floating-point round-off
(see src/test_rfm_torch.py). Pairwise distances are computed with torch.cdist in exact mode
('donot_use_mm_for_euclid_dist'), so that the 1e-4 threshold on zero distances behaves as in scipy.
"""

from __future__ import annotations

import math

import numpy as np
import torch

from .RFM_class import train_gp_ARD

_CDIST_MODE = "donot_use_mm_for_euclid_dist"


# ---------------------------------------------------------------------------------------------------------
# Linear algebra helpers (mirror the numpy helpers)
# ---------------------------------------------------------------------------------------------------------
def project_to_spd_t(M, eps=None):
    """Clip the eigenvalues of the symmetric part of M at eps (computed in float64)."""
    dtype = M.dtype
    w, U = torch.linalg.eigh(0.5 * (M + M.T).to(torch.float64))
    if eps is None:  # same default as synt_data.project_to_spd
        eps = 1e-8 * max(w.max().item(), 1.0)
    return ((U * w.clamp_min(eps)) @ U.T).to(dtype)


def _metric_factor(M):
    """F with M = F F^T: Cholesky, eigen square root if M is only PSD (as synt_data._metric_factor_np)."""
    M = 0.5 * (M + M.T)
    L, info = torch.linalg.cholesky_ex(M)
    if int(info) == 0:
        return L
    w, U = torch.linalg.eigh(M)
    return U * w.clamp_min(0).sqrt()


def mahalanobis_dist(X1, X2, M):
    """sqrt((x - z)^T M (x - z)) for all pairs; equivalent to scipy cdist(..., 'mahalanobis', VI=M)."""
    F = _metric_factor(M)
    return torch.cdist(X1 @ F, X2 @ F, compute_mode=_CDIST_MODE)


def _safe_metric(M):
    """K_mah projects M to SPD before computing distances if an eigenvalue is <= 1e-6."""
    if torch.linalg.eigvalsh(0.5 * (M + M.T)).min() <= 1e-6:
        M = project_to_spd_t(M)
    return M


def kernel_matrix(X1, X2, M, gamma, var, kernel_type):
    """Kernel of RFM_class (K_mah / K_matern) for given metric M."""
    if kernel_type in ("MahalanobisLaplace", "LaplaceSquared"):
        r = mahalanobis_dist(X1, X2, _safe_metric(M))
        if kernel_type == "LaplaceSquared":
            r = r * r
        return var * torch.exp(-gamma * r)
    if kernel_type == "Matern":  # K_matern: GPyTorch Matern-3/2 on x @ sqrt(M), length-scale 1
        w, V = torch.linalg.eigh(0.5 * (M + M.T))
        sqrt_M = (V * w.clamp_min(1e-8).sqrt()) @ V.T
        r = torch.cdist(X1 @ sqrt_M.T, X2 @ sqrt_M.T, compute_mode=_CDIST_MODE)
        s = math.sqrt(3.0) * r
        return var * (1.0 + s) * torch.exp(-s)
    raise ValueError(kernel_type)


def _cholesky_or_project(K, jitter):
    """np.linalg.cholesky(K + jitter I); on failure project K to SPD (eps=1e-6) and retry, as in train_rfm."""
    n = K.shape[0]
    L, info = torch.linalg.cholesky_ex(K + jitter * torch.eye(n, dtype=K.dtype, device=K.device))
    if int(info) == 0:
        return L, K
    K = project_to_spd_t(K, eps=1e-6)
    K = 0.5 * (K + K.T)
    L = torch.linalg.cholesky(K + jitter * torch.eye(n, dtype=K.dtype, device=K.device))
    return L, K


def _solve(L, y):
    return torch.cholesky_solve(y[:, None], L)[:, 0]


def agop(X, alpha, M, gamma, kernel_type):
    """Average gradient outer product of f(x) = sum_i alpha_i k_M(x, x_i) at the training points
    (RFM_class.gradient_wrt_X_kern; kernel evaluated with var = 1 as there)."""
    M = 0.5 * (M + M.T)
    r = mahalanobis_dist(X, X, M)
    r = torch.where(r < 1e-4, torch.zeros_like(r), r)
    K = kernel_matrix(X, X, M, gamma, 1.0, kernel_type)
    if kernel_type == "MahalanobisLaplace":
        Kg = torch.where(r > 0, K / torch.where(r > 0, r, torch.ones_like(r)), torch.zeros_like(r))
    elif kernel_type == "LaplaceSquared":
        Kg = K
    else:  # Matern, same closed form as gradient_wrt_X_kern (nu = 1.5)
        Kg = torch.where(r < 1e-12, torch.zeros_like(r), -(gamma**2) * torch.exp(-gamma * r))
    del K, r
    XM = X @ M
    A = alpha[None, :] * Kg
    del Kg
    G = A @ XM - A.sum(dim=1, keepdim=True) * XM
    del A
    if kernel_type == "MahalanobisLaplace":
        G = -gamma * G
    return G.T @ G / G.shape[0]


@torch.enable_grad()  # train_gp_ARD needs autograd (the RFM loop runs under no_grad)
def _ard_refine(X, y, M, trace_norm, isotropic, dtype, device):
    """ARD rescaling of the eigenvalues of M (RFM_class.train_gp_ARD, float32 as in the numpy version)."""
    torch.set_default_dtype(torch.float32)
    torch.manual_seed(0)
    M_np, _, _, gamma, output_scale = train_gp_ARD(
        T=100, X_train=X.to(torch.float32), y_train=y.to(torch.float32), M_hat=M.to(torch.float32),
        trace_norm=trace_norm, isotropic=isotropic)
    M = torch.as_tensor(np.asarray(M_np), dtype=dtype, device=device)
    if torch.linalg.eigvalsh(M).min() < 1e-6:
        M = project_to_spd_t(M, eps=1e-6)
        M = 0.5 * (M + M.T)
    return M, float(gamma), float(output_scale)


# ---------------------------------------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------------------------------------
@torch.no_grad()
def train_rfm_torch(X_train, y_train, T=3, gamma=1.0, lam=1e-3, ARD=False, each_iter=True,
                    kernel_type="MahalanobisLaplace", trace_norm=True, isotropic=False,
                    dtype=torch.float64, device=None, keep_kernel=False):
    """Returns dict with M_rfm (numpy), alpha (numpy), gamma, output_scale, list_rmse, K_rfm (torch or None)."""
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    X = torch.as_tensor(np.asarray(X_train), dtype=dtype, device=device)
    y = torch.as_tensor(np.asarray(y_train), dtype=dtype, device=device).reshape(-1)
    n, d = X.shape
    M = torch.eye(d, dtype=dtype, device=device)
    output_scale = 1.0
    list_rmse = []

    def fit_alpha(K, jitter):
        L, K = _cholesky_or_project(K, lam + jitter)
        alpha = _solve(L, y)
        list_rmse.append(torch.sqrt(torch.mean((y - K @ alpha) ** 2)).item())
        return alpha, K

    # initial fit with M = I (only for the RMSE trace, as in train_rfm)
    K = kernel_matrix(X, X, M, gamma, output_scale, kernel_type)
    L = torch.linalg.cholesky(K + (lam + 1e-4) * torch.eye(n, dtype=dtype, device=device))
    alpha = _solve(L, y)
    list_rmse.append(torch.sqrt(torch.mean((y - K @ alpha) ** 2)).item())
    del K, L

    for _ in range(T):
        K_m = kernel_matrix(X, X, M, gamma, output_scale, kernel_type)
        L, K_m = _cholesky_or_project(K_m, lam + 1e-6)
        alpha = _solve(L, y)
        del K_m, L

        M = agop(X, alpha, M, gamma, kernel_type)
        M = 0.5 * (M + M.T)
        if torch.linalg.eigvalsh(M).min() <= 1e-6:
            M = project_to_spd_t(M, eps=1e-5)
            M = 0.5 * (M + M.T)
        if trace_norm:
            M = (d / torch.trace(M)) * M

        if each_iter and ARD:
            M, gamma, output_scale = _ard_refine(X, y, M, trace_norm, isotropic, dtype, device)

        K_rfm = kernel_matrix(X, X, M, gamma, output_scale, kernel_type)
        alpha, K_rfm = fit_alpha(K_rfm, 1e-4)
        del K_rfm

    if not each_iter and ARD:
        M, gamma, output_scale = _ard_refine(X, y, M, trace_norm, isotropic, dtype, device)

    K_rfm = kernel_matrix(X, X, M, gamma, output_scale, kernel_type)
    alpha, K_rfm = fit_alpha(K_rfm, 1e-4)

    if torch.linalg.eigvalsh(M).min() <= 1e-6:
        M = project_to_spd_t(M, eps=1e-6)
        M = 0.5 * (M + M.T)

    return {"M_rfm": M.cpu().numpy().astype(np.float64), "alpha": alpha.cpu().numpy(), "gamma": float(gamma),
            "output_scale": float(output_scale), "list_rmse": list_rmse,
            "K_rfm": K_rfm if keep_kernel else None}


class RFMTorch:
    """Drop-in replacement for utils.RFM (benchmark use): RFMTorch(X, y, T=3, ...).fit(); then .M_rfm, .gamma."""

    def __init__(self, X_train, y_train, T=10, gamma=1.0, lam=1e-3, ARD=False, each_iter=True,
                 kernel_type="MahalanobisLaplace", isotropic=False, dtype=torch.float64, device=None,
                 keep_kernel=False, **ignored):
        if kernel_type not in ("MahalanobisLaplace", "Matern", "LaplaceSquared"):
            raise ValueError("kernel_type must be 'MahalanobisLaplace', 'Matern', or 'LaplaceSquared'")
        unsupported = {k: v for k, v in ignored.items()
                       if k in ("K_true", "X_full", "alignf", "M_true", "y_train_full", "baseline", "norm_control") and v}
        if unsupported:
            raise NotImplementedError(f"RFMTorch does not support {sorted(unsupported)}; use utils.RFM")
        self.X_train, self.y_train = X_train, y_train
        self.T, self.gamma, self.lam = T, gamma, lam
        self.ARD, self.each_iter, self.kernel_type, self.isotropic = bool(ARD), each_iter, kernel_type, isotropic
        self.dtype, self.device, self.keep_kernel = dtype, device, keep_kernel
        self.M_rfm = self.alpha = self.K_rfm = None
        self.output_scale = 1.0
        self.list_rmse = []
        np.random.seed(0)
        torch.manual_seed(0)

    def fit(self, trace_norm=True):
        out = train_rfm_torch(self.X_train, self.y_train, T=self.T, gamma=self.gamma, lam=self.lam, ARD=self.ARD,
                              each_iter=self.each_iter, kernel_type=self.kernel_type, trace_norm=trace_norm,
                              isotropic=self.isotropic, dtype=self.dtype, device=self.device,
                              keep_kernel=self.keep_kernel)
        for k, v in out.items():
            setattr(self, k, v)
        return self

    @torch.no_grad()
    def predict(self, X_t):
        dev = torch.device(self.device or ("cuda" if torch.cuda.is_available() else "cpu"))
        Xt = torch.as_tensor(np.asarray(X_t), dtype=self.dtype, device=dev)
        X = torch.as_tensor(np.asarray(self.X_train), dtype=self.dtype, device=dev)
        M = torch.as_tensor(self.M_rfm, dtype=self.dtype, device=dev)
        K = kernel_matrix(Xt, X, M, self.gamma, 1.0, self.kernel_type)  # var = 1 as in RFM.predict
        return (K @ torch.as_tensor(self.alpha, dtype=self.dtype, device=dev)).cpu().numpy()
