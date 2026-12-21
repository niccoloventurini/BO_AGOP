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


def _laplace_from_dist_(r, gamma, var, squared):
    """In place: r <- var * exp(-gamma * r) (r**2 if squared); same floating-point operations as before."""
    if squared:
        r.square_()
    r.mul_(-gamma).exp_()
    if var != 1.0:
        r.mul_(var)
    return r


def kernel_matrix(X1, X2, M, gamma, var, kernel_type, matern_ls="one"):
    """Kernel of RFM_class (K_mah / K_matern) for given metric M. Memory: at most two n1 x n2 arrays.
    Matern 3/2 on x @ sqrt(M): matern_ls='one' (thesis, K_matern): length-scale 1, (1 + sqrt3 r) exp(-sqrt3 r), gamma
    not used; matern_ls='gamma': length-scale sqrt3 / gamma, (1 + gamma r) exp(-gamma r). agop() uses the gradient of
    the same kernel in both cases (2026-12-16; before, it always used g = gamma, wrong with 'one': OpenML log bug 7)."""
    if kernel_type in ("MahalanobisLaplace", "LaplaceSquared"):
        r = mahalanobis_dist(X1, X2, _safe_metric(M))
        return _laplace_from_dist_(r, gamma, var, kernel_type == "LaplaceSquared")
    if kernel_type == "Matern":  # K_matern: GPyTorch Matern-3/2 on x @ sqrt(M), length-scale 1
        w, V = torch.linalg.eigh(0.5 * (M + M.T))
        sqrt_M = (V * w.clamp_min(1e-8).sqrt()) @ V.T
        s = torch.cdist(X1 @ sqrt_M.T, X2 @ sqrt_M.T, compute_mode=_CDIST_MODE)
        s.mul_(float(gamma) if matern_ls == "gamma" else math.sqrt(3.0))
        E = torch.neg(s).exp_()
        return s.add_(1.0).mul_(var).mul_(E)  # var * (1 + s) * exp(-s)
    raise ValueError(kernel_type)


def _cholesky_or_project(K, jitter):
    """np.linalg.cholesky(K + jitter I); on failure project K to SPD (eps=1e-6) and retry, as in train_rfm.
    The jitter is added to the diagonal of K in place (no n x n identity / copy) and removed afterwards."""
    diag = K.diagonal()
    diag.add_(jitter)
    L, info = torch.linalg.cholesky_ex(K)
    diag.sub_(jitter)
    if int(info) == 0:
        return L, K
    del L
    K = project_to_spd_t(K, eps=1e-6)
    K = 0.5 * (K + K.T)
    K.diagonal().add_(jitter)
    L = torch.linalg.cholesky(K)
    K.diagonal().sub_(jitter)
    return L, K


def _solve(L, y):
    return torch.cholesky_solve(y[:, None], L)[:, 0]


def matrix_power_psd(M, p):
    """M^p for a symmetric PSD matrix: V diag(max(lambda, 0)^p) V^T (same eigenvectors)."""
    w, V = torch.linalg.eigh(0.5 * (M + M.T))
    Mp = (V * w.clamp_min(0.0).pow(p)) @ V.T
    return 0.5 * (Mp + Mp.T)


def effective_rank(M):
    """Participation ratio (sum lambda)^2 / sum lambda^2 of a symmetric PSD matrix."""
    w = np.clip(np.linalg.eigvalsh(np.asarray(M, dtype=np.float64)), 0.0, None)
    return float(w.sum() ** 2 / (w ** 2).sum())


def matern_rate(gamma, matern_ls):
    """g of the Matern 3/2 kernel (1 + g r) exp(-g r) of kernel_matrix: sqrt3 (length-scale 1) or gamma."""
    if matern_ls == "one":
        return math.sqrt(3.0)
    if matern_ls == "gamma":
        return float(gamma)
    raise ValueError(f"matern_ls={matern_ls!r}")


def agop(X, alpha, M, gamma, kernel_type, matern_ls="one"):
    """Average gradient outer product of f(x) = sum_i alpha_i k_M(x, x_i) at the training points
    (RFM_class.gradient_wrt_X_kern; kernel evaluated with var = 1 as there). Exact gradients of the kernel of
    kernel_matrix(..., matern_ls), constant factors included:
      Laplace         -gamma exp(-gamma r) / r       M (x - z)
      LaplaceSquared  -2 gamma exp(-gamma r^2)       M (x - z)   (factor 2 gamma added 2026-12-16)
      Matern 3/2      -g^2 exp(-g r)                 M (x - z),  g = matern_rate(gamma, matern_ls)
    For Laplace the gradient at r = 0 is undefined: pairs with r < 1e-4 are left out (as in the numpy version)."""
    M = 0.5 * (M + M.T)
    r = mahalanobis_dist(X, X, M)
    zero = r < 1e-4  # distances set to 0 in gradient_wrt_X_kern (gradient term = 0 there)
    if kernel_type == "Matern":  # same closed form as gradient_wrt_X_kern (nu = 1.5): -(g^2) exp(-g r)
        g = matern_rate(gamma, matern_ls)
        Kg = r.mul_(-g).exp_().mul_(-(g**2))
    else:
        if torch.linalg.eigvalsh(M).min() > 1e-6:  # K_mah would not project M: same distances, reuse r
            K = (torch.mul(r, r) if kernel_type == "LaplaceSquared" else r.clone()).mul_(-gamma)
            K.exp_()
        else:
            K = kernel_matrix(X, X, M, gamma, 1.0, kernel_type)
        if kernel_type == "MahalanobisLaplace":
            Kg = K.div_(r.masked_fill_(zero, 1.0)).masked_fill_(zero, 0.0)
        else:  # LaplaceSquared: gradient_wrt_X_kern uses K itself, without zeroing small distances
            Kg = K
        del r
    if kernel_type == "Matern":
        Kg.masked_fill_(zero, 0.0)
    del zero
    XM = X @ M
    A = Kg.mul_(alpha[None, :])  # alpha_j * Kg_ij, in place
    G = A @ XM - A.sum(dim=1, keepdim=True) * XM
    del A, Kg
    if kernel_type == "MahalanobisLaplace":
        G = -gamma * G
    elif kernel_type == "LaplaceSquared":
        G = (-2.0 * gamma) * G
    return G.T @ G / G.shape[0]


@torch.enable_grad()  # train_gp_ARD needs autograd (the RFM loop runs under no_grad)
def _ard_refine(X, y, M, trace_norm, isotropic, dtype, device, ard_iters=100, ard_lr=0.001, ard_ls_bounds=(0.05, 5.0),
                ard_kernel='laplace'):
    """ARD rescaling of the eigenvalues of M (RFM_class.train_gp_ARD, float32 as in the numpy version)."""
    torch.set_default_dtype(torch.float32)
    torch.manual_seed(0)
    M_np, ard_model, _, gamma, output_scale = train_gp_ARD(
        T=ard_iters, X_train=X.to(torch.float32), y_train=y.to(torch.float32), M_hat=M.to(torch.float32),
        trace_norm=trace_norm, isotropic=isotropic, lr=ard_lr, ls_bounds=tuple(ard_ls_bounds), kernel=ard_kernel)
    M = torch.as_tensor(np.asarray(M_np), dtype=dtype, device=device)
    if torch.linalg.eigvalsh(M).min() < 1e-6:
        M = project_to_spd_t(M, eps=1e-6)
        M = 0.5 * (M + M.T)
    ard_info = {"ard_steps": int(ard_model.ard_steps), "ard_early_stop": bool(ard_model.ard_early_stop)}
    return M, float(gamma), float(output_scale), ard_info


def median_gamma(X, M, kernel_type, max_points=2000, seed=0):
    """Bandwidth from the median heuristic under the current metric M (on at most max_points points):
    Laplace and Matern (matern_ls='gamma'): gamma = 1 / median distance; LaplaceSquared: 1 / median squared distance."""
    if kernel_type not in ("MahalanobisLaplace", "LaplaceSquared", "Matern"):
        raise NotImplementedError(kernel_type)
    n = X.shape[0]
    if n > max_points:
        g = torch.Generator(device="cpu").manual_seed(seed)
        X = X[torch.randperm(n, generator=g)[:max_points].to(X.device)]
    r = mahalanobis_dist(X, X, M)
    r = r[torch.ones_like(r, dtype=torch.bool).triu_(diagonal=1)]
    r = r[r > 0]
    med = torch.median(r * r if kernel_type == "LaplaceSquared" else r).item()
    return 1.0 / med if med > 0 else 1.0


def _spd_safeguard(M, floor, thr_abs, eps_abs):
    """SPD safeguard of train_rfm: if min eigenvalue <= thr, clip eigenvalues at eps.
    floor='absolute' (thesis): thr = thr_abs, eps = eps_abs.
    floor='relative': thresholds scaled by the largest eigenvalue, so that the ratios between eigenvalues (the
    learned directions) survive when the AGOP is small in absolute value (high dimension, narrow kernel)."""
    eig = torch.linalg.eigvalsh(M)
    scale = eig.max().item() if (floor == "relative" and eig.max().item() > 0) else 1.0
    thr, eps = thr_abs * scale, eps_abs * scale
    info = {"eig_max": eig.max().item(), "eig_min": eig.min().item(), "n_below": int((eig <= thr).sum().item()),
            "clipped": bool(eig.min().item() <= thr)}
    if info["clipped"]:
        M = project_to_spd_t(M, eps=eps)
        M = 0.5 * (M + M.T)
    return M, info


# ---------------------------------------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------------------------------------
@torch.no_grad()
def train_rfm_torch(X_train, y_train, T=3, gamma=1.0, lam=1e-3, ARD=False, each_iter=True,
                    kernel_type="MahalanobisLaplace", trace_norm=True, isotropic=False,
                    dtype=torch.float64, device=None, keep_kernel=False, ard_iters=100, ard_lr=0.001,
                    spd_floor="absolute", gamma_mode="fixed", ard_ls_bounds=(0.05, 5.0), ard_kernel="laplace",
                    matern_ls="one", agop_power=1.0):
    """Returns dict with M_rfm (numpy), alpha (numpy), gamma, output_scale, list_rmse, K_rfm (torch or None),
    diagnostics (per iteration: gamma used, AGOP eigenvalues, SPD clipping).

    Variants (defaults = thesis):
      spd_floor   'absolute' | 'relative'   SPD safeguard after the AGOP (see _spd_safeguard)
      gamma_mode  'fixed' | 'median'        bandwidth during the RFM iterations: fixed (gamma) or median heuristic
                                            under the current M at every iteration; with ARD each iteration only the
                                            first iteration uses the median (afterwards gamma comes from the ARD);
                                            without ARD the returned gamma is the median under the final M.
      ard_ls_bounds                         bounds of the ARD length-scale (thesis: (0.05, 5)).
      ard_kernel  'laplace' | 'squared' | 'matern'   kernel of the ARD fit (thesis: Laplace, Sec. 4.2); the
                                            returned gamma is the one of that kernel (1/ls, 1/ls^2, sqrt3/ls).
      matern_ls   'one' | 'gamma'           Matern length-scale: 1 (thesis) or sqrt3 / gamma (see kernel_matrix);
                                            the AGOP uses the gradient of the same kernel. With 'one' gamma is not used
                                            by the kernel (an ARD bandwidth is then lost).
      agop_power  float in (0, 1]           M <- AGOP^agop_power after the SPD safeguard, before the trace
                                            normalisation (thesis: 1). Same eigenvectors, eigenvalues lambda^p: p < 1
                                            counters the sharpening of the spectrum over the iterations (the AGOP of a
                                            kernel in metric M contains M twice). 1/2 and 1/4 as in xRFM
                                            (Beaglehole et al. 2025); with lin-RFM, p = alpha gives IRLS-q with
                                            q = 2 - 4 alpha (Radhakrishnan, Belkin, Drusvyatskiy 2024)."""
    if spd_floor not in ("absolute", "relative") or gamma_mode not in ("fixed", "median"):
        raise ValueError(f"spd_floor={spd_floor!r}, gamma_mode={gamma_mode!r}")
    if matern_ls not in ("one", "gamma"):
        raise ValueError(f"matern_ls={matern_ls!r}")
    if not 0.0 < float(agop_power) <= 1.0:
        raise ValueError(f"agop_power={agop_power!r} must be in (0, 1]")
    if kernel_type == "Matern" and gamma_mode == "median" and matern_ls == "one":
        raise ValueError("gamma_mode='median' with Matern needs matern_ls='gamma' (with length-scale 1 gamma is unused)")

    def km(X1, X2, M, gamma, var, kt):  # same kernel (and Matern length-scale) everywhere in this fit
        return kernel_matrix(X1, X2, M, gamma, var, kt, matern_ls)
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    X = torch.as_tensor(np.asarray(X_train), dtype=dtype, device=device)
    y = torch.as_tensor(np.asarray(y_train), dtype=dtype, device=device).reshape(-1)
    n, d = X.shape
    M = torch.eye(d, dtype=dtype, device=device)
    output_scale = 1.0
    list_rmse, diagnostics = [], []
    ard_kw = dict(ard_iters=ard_iters, ard_lr=ard_lr, ard_ls_bounds=ard_ls_bounds, ard_kernel=ard_kernel)

    def fit_alpha(K, jitter):
        L, K = _cholesky_or_project(K, lam + jitter)
        alpha = _solve(L, y)
        list_rmse.append(torch.sqrt(torch.mean((y - K @ alpha) ** 2)).item())
        return alpha, K

    if gamma_mode == "median":
        gamma = median_gamma(X, M, kernel_type)

    # initial fit with M = I (only for the RMSE trace, as in train_rfm)
    K = km(X, X, M, gamma, output_scale, kernel_type)
    K.diagonal().add_(lam + 1e-4)
    L = torch.linalg.cholesky(K)  # no projection fallback here, as in train_rfm
    K.diagonal().sub_(lam + 1e-4)
    alpha = _solve(L, y)
    list_rmse.append(torch.sqrt(torch.mean((y - K @ alpha) ** 2)).item())
    del K, L

    for t in range(T):
        if gamma_mode == "median" and not (ARD and each_iter and t > 0):
            gamma = median_gamma(X, M, kernel_type)
        diag = {"iter": t, "gamma_agop": float(gamma)}
        K_m = km(X, X, M, gamma, output_scale, kernel_type)
        L, K_m = _cholesky_or_project(K_m, lam + 1e-6)
        alpha = _solve(L, y)
        del K_m, L

        M = agop(X, alpha, M, gamma, kernel_type, matern_ls)
        M = 0.5 * (M + M.T)
        M, info = _spd_safeguard(M, spd_floor, 1e-6, 1e-5)
        diag.update({f"agop_{k}": v for k, v in info.items()})
        if agop_power != 1.0:
            M = matrix_power_psd(M, agop_power)
        if trace_norm:
            M = (d / torch.trace(M)) * M

        if each_iter and ARD:
            M, gamma, output_scale, ard_info = _ard_refine(X, y, M, trace_norm, isotropic, dtype, device, **ard_kw)
            diag.update({"gamma_ard": float(gamma), "output_scale_ard": float(output_scale), **ard_info})

        K_rfm = km(X, X, M, gamma, output_scale, kernel_type)
        alpha, K_rfm = fit_alpha(K_rfm, 1e-4)
        del K_rfm
        diagnostics.append(diag)

    if not each_iter and ARD:
        M, gamma, output_scale, ard_info = _ard_refine(X, y, M, trace_norm, isotropic, dtype, device, **ard_kw)
        diagnostics.append({"iter": "ard_final", **ard_info})
    elif gamma_mode == "median" and not ARD:
        gamma = median_gamma(X, M, kernel_type)  # bandwidth matching the final metric

    K_rfm = km(X, X, M, gamma, output_scale, kernel_type)
    alpha, K_rfm = fit_alpha(K_rfm, 1e-4)

    M, info = _spd_safeguard(M, spd_floor, 1e-6, 1e-6)
    diagnostics.append({"iter": "final", "gamma": float(gamma), **{f"final_{k}": v for k, v in info.items()}})

    return {"M_rfm": M.cpu().numpy().astype(np.float64), "alpha": alpha.cpu().numpy(), "gamma": float(gamma),
            "output_scale": float(output_scale), "list_rmse": list_rmse, "diagnostics": diagnostics,
            "K_rfm": K_rfm if keep_kernel else None}


class RFMTorch:
    """Drop-in replacement for utils.RFM (benchmark use): RFMTorch(X, y, T=3, ...).fit(); then .M_rfm, .gamma."""

    def __init__(self, X_train, y_train, T=10, gamma=1.0, lam=1e-3, ARD=False, each_iter=True,
                 kernel_type="MahalanobisLaplace", isotropic=False, dtype=torch.float64, device=None,
                 keep_kernel=False, ard_iters=100, ard_lr=0.001, spd_floor="absolute", gamma_mode="fixed",
                 ard_ls_bounds=(0.05, 5.0), ard_kernel="laplace", matern_ls="one", agop_power=1.0, **ignored):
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
        self.ard_iters, self.ard_lr = ard_iters, ard_lr
        self.spd_floor, self.gamma_mode, self.ard_ls_bounds = spd_floor, gamma_mode, ard_ls_bounds
        self.ard_kernel = ard_kernel
        self.matern_ls = matern_ls
        self.agop_power = agop_power
        self.diagnostics = []
        self.M_rfm = self.alpha = self.K_rfm = None
        self.output_scale = 1.0
        self.list_rmse = []
        np.random.seed(0)
        torch.manual_seed(0)

    def fit(self, trace_norm=True):
        out = train_rfm_torch(self.X_train, self.y_train, T=self.T, gamma=self.gamma, lam=self.lam, ARD=self.ARD,
                              each_iter=self.each_iter, kernel_type=self.kernel_type, trace_norm=trace_norm,
                              isotropic=self.isotropic, dtype=self.dtype, device=self.device,
                              keep_kernel=self.keep_kernel, ard_iters=self.ard_iters, ard_lr=self.ard_lr,
                              spd_floor=self.spd_floor, gamma_mode=self.gamma_mode,
                              ard_ls_bounds=self.ard_ls_bounds, ard_kernel=self.ard_kernel,
                              matern_ls=self.matern_ls, agop_power=self.agop_power)
        for k, v in out.items():
            setattr(self, k, v)
        return self

    @torch.no_grad()
    def predict(self, X_t):
        dev = torch.device(self.device or ("cuda" if torch.cuda.is_available() else "cpu"))
        Xt = torch.as_tensor(np.asarray(X_t), dtype=self.dtype, device=dev)
        X = torch.as_tensor(np.asarray(self.X_train), dtype=self.dtype, device=dev)
        M = torch.as_tensor(self.M_rfm, dtype=self.dtype, device=dev)
        K = kernel_matrix(Xt, X, M, self.gamma, 1.0, self.kernel_type, self.matern_ls)  # var = 1 as in RFM.predict
        return (K @ torch.as_tensor(self.alpha, dtype=self.dtype, device=dev)).cpu().numpy()