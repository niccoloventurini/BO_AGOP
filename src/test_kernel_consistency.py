"""
Consistency of the three kernels (MahalanobisLaplace, LaplaceSquared, Matern 3/2) across RFM step, ARD step,
GP-RFM model and the BoTorch surrogate of the BO scripts (review of 2026-12-16).

  1. GP-RFM posterior (ExactGPModel_RFM from get_gpy_model) == posterior of the BoTorch SingleTaskGP built from
     deepcopy(covar_module) as in src/BO/run_bo.py, with and without the MLE stage (train_mle); the MLE stage keeps M.
     Failed for Matern before 2026-12-16 (the metric was applied outside covar_module and was lost).
  2. AGOP (rfm_torch.agop and numpy RFM_class.gradient_wrt_X_kern) == AGOP of autograd gradients of the kernel
     actually used (rfm_torch.kernel_matrix), constant factors included, for both Matern length-scale options.
  3. ARD step with the matched kernel: out_scale * k(M_star, gamma_ard) reproduces the kernel the ARD GP fitted.
  4. get_gpy_model uses the RFM gamma as is (no cap); run_bo defaults and the stored configuration.

Run from the repository root:  CUDA_VISIBLE_DEVICES= uv run python -m pytest -q src/test_kernel_consistency.py
"""
import copy
import math
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "BO"))
warnings.filterwarnings("ignore")

from botorch.models import SingleTaskGP  # noqa: E402

from utils import get_gpy_model  # noqa: E402
from utils.gp_fit import train_mle  # noqa: E402
from utils.RFM_class import gradient_wrt_X_kern, train_gp_ARD  # noqa: E402
from utils.rfm_torch import agop, kernel_matrix  # noqa: E402

DT = torch.float64
KERNEL_CASES = [("MahalanobisLaplace", "one"), ("LaplaceSquared", "one"), ("Matern", "one"), ("Matern", "gamma")]
ARD_MATCH = {"MahalanobisLaplace": "laplace", "LaplaceSquared": "squared", "Matern": "matern"}


def _metric(d, seed=0, top=None):
    g = torch.Generator().manual_seed(seed)
    if top is not None:  # strongly anisotropic metric (one dominant direction)
        M = torch.diag(torch.tensor([top] + [0.01] * (d - 1), dtype=DT))
    else:
        A = torch.randn(d, d, generator=g, dtype=DT)
        M = A @ A.T / d + 0.1 * torch.eye(d, dtype=DT)
    return M * (d / torch.trace(M))


def _closed_form(r, gamma, kernel_type, matern_ls):
    if kernel_type == "MahalanobisLaplace":
        return torch.exp(-gamma * r)
    if kernel_type == "LaplaceSquared":
        return torch.exp(-gamma * r ** 2)
    g = math.sqrt(3.0) if matern_ls == "one" else gamma
    return (1 + g * r) * torch.exp(-g * r)


# ------------------------------------------------------------------------------------------------------------------
# 1. GP-RFM == BoTorch surrogate
# ------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("mle", [False, True])
@pytest.mark.parametrize("kernel_type,matern_ls", KERNEL_CASES)
def test_gp_rfm_posterior_equals_botorch_surrogate(kernel_type, matern_ls, mle):
    torch.manual_seed(0)
    d = 5
    Xtr = torch.rand(30, d, dtype=DT) * 2 - 1
    ytr = torch.sin(4 * Xtr[:, 0])                     # depends on x_0 only
    Xq = torch.rand(100, d, dtype=DT) * 2 - 1
    M = _metric(d, top=25.0)
    model, lik = get_gpy_model(Xtr=Xtr, ytr=ytr, M_=M, gamma_=0.7, kernel_type=kernel_type, it=10,
                               matern_ls=matern_ls)
    buffers_before = {k: v.detach().double().cpu().clone() for k, v in model.covar_module.named_buffers()
                      if k.endswith("M_true") or k.endswith("sqrt_M")}
    assert buffers_before, "the fixed metric must be a buffer of covar_module"
    if mle:
        hp_before = [p.detach().double().cpu().clone() for p in model.covar_module.parameters()]
        train_mle(model, lik, Xtr, ytr, 30, 0.05, DT, torch.device("cpu"))
        hp_after = [p.detach().double().cpu() for p in model.covar_module.parameters()]
        assert any(not torch.allclose(a, b) for a, b in zip(hp_before, hp_after)), "MLE must refit hyper-parameters"
        for k, v in model.covar_module.named_buffers():  # the metric itself stays fixed
            if k in buffers_before:
                assert torch.allclose(v.double().cpu(), buffers_before[k], atol=1e-6), k
    model = model.to(device="cpu", dtype=DT); lik = lik.to(device="cpu", dtype=DT)
    model.set_train_data(Xtr, ytr, strict=False)
    model.eval(); lik.eval()
    with torch.no_grad():
        post = model(Xq)
        gp = SingleTaskGP(train_X=Xtr, train_Y=ytr[:, None], covar_module=copy.deepcopy(model.covar_module),
                          mean_module=copy.deepcopy(model.mean_module), outcome_transform=None)
        gp.likelihood = copy.deepcopy(lik)
        gp.eval(); gp.likelihood.eval()
        post_bo = gp.posterior(Xq)
    torch.testing.assert_close(post_bo.mean.squeeze(-1), post.mean, atol=1e-8, rtol=1e-8)
    torch.testing.assert_close(post_bo.variance.squeeze(-1), post.variance, atol=1e-8, rtol=1e-8)


def test_matern_metric_inside_covar_module():
    """The Matern GP-RFM kernel is base(sqrt(M) x, sqrt(M) x'), i.e. rfm_torch.kernel_matrix with the same M."""
    torch.manual_seed(1)
    d = 4
    X = torch.randn(20, d, dtype=DT)
    M = _metric(d, seed=1)
    for matern_ls in ("one", "gamma"):
        model, _ = get_gpy_model(Xtr=X, ytr=torch.randn(20, dtype=DT), M_=M, gamma_=0.8, var_=1.7,
                                 kernel_type="Matern", it=1, matern_ls=matern_ls)
        cm = copy.deepcopy(model.covar_module).to(device="cpu", dtype=DT)
        with torch.no_grad():
            K = cm(X).to_dense()
        K_rfm = kernel_matrix(X, X, M, 0.8, cm.outputscale.item(), "Matern", matern_ls)
        torch.testing.assert_close(K, K_rfm, atol=2e-6, rtol=0)  # float32 storage in get_gpy_model


# ------------------------------------------------------------------------------------------------------------------
# 2. AGOP == autograd of the kernel actually used
# ------------------------------------------------------------------------------------------------------------------
def _agop_autograd(X, alpha, M, gamma, kernel_type, matern_ls):
    G = []
    n = X.shape[0]
    for i in range(n):
        x = X[i:i + 1].clone().requires_grad_(True)
        keep = torch.arange(n) != i  # self term: gradient 0 (Laplace: undefined, set to 0 as in the code)
        D = x - X[keep]
        r = torch.sqrt(torch.einsum("jk,kl,jl->j", D, M, D))
        f = (alpha[keep] * _closed_form(r, gamma, kernel_type, matern_ls)).sum()
        G.append(torch.autograd.grad(f, x)[0])
    G = torch.cat(G)
    return G.T @ G / n


@pytest.mark.parametrize("kernel_type,matern_ls", KERNEL_CASES)
@pytest.mark.parametrize("gamma", [0.4, 1.3])
def test_agop_matches_autograd(kernel_type, matern_ls, gamma):
    torch.manual_seed(2)
    n, d = 30, 5
    X = torch.randn(n, d, dtype=DT)
    alpha = torch.randn(n, dtype=DT)
    M = _metric(d, seed=2)
    # the closed form used for autograd is the kernel of the RFM step
    F = torch.linalg.cholesky(M)
    r = torch.cdist(X @ F, X @ F, compute_mode="donot_use_mm_for_euclid_dist")  # exact zeros on the diagonal
    torch.testing.assert_close(kernel_matrix(X, X, M, gamma, 1.0, kernel_type, matern_ls),
                               _closed_form(r, gamma, kernel_type, matern_ls), atol=1e-12, rtol=0)
    M_true = _agop_autograd(X, alpha, M, gamma, kernel_type, matern_ls)
    M_torch = agop(X, alpha, M, gamma, kernel_type, matern_ls)
    torch.testing.assert_close(M_torch, M_true, atol=0, rtol=1e-10)  # raw, constant factors included
    M_np = gradient_wrt_X_kern(X.numpy(), alpha.numpy(), M.numpy(), gamma=gamma, kernel_type=kernel_type,
                               matern_ls=matern_ls)
    np.testing.assert_allclose(M_np, M_true.numpy(), rtol=1e-10, atol=0)


# ------------------------------------------------------------------------------------------------------------------
# 3. ARD step with the matched kernel
# ------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("kernel_type", ["MahalanobisLaplace", "LaplaceSquared", "Matern"])
def test_ard_match_reproduces_fitted_kernel(kernel_type):
    torch.manual_seed(3)
    d = 5
    X = torch.rand(60, d) * 2 - 1
    y = torch.sin(3 * X[:, 0]) + 0.3 * X[:, 1]
    M_hat = _metric(d, seed=3).float()
    M_star, model, _, gamma, out_scale = train_gp_ARD(T=60, X_train=X, y_train=y, M_hat=M_hat, lr=0.05,
                                                     kernel=ARD_MATCH[kernel_type])
    U = torch.as_tensor(np.linalg.eigh(M_hat.numpy())[1], dtype=torch.float32)  # rotation used by train_gp_ARD
    dev = model.train_inputs[0].device
    with torch.no_grad():
        K_ard = model.covar_module((X @ U).to(dev)).to_dense().double().cpu()
    K = kernel_matrix(X.double(), X.double(), torch.as_tensor(M_star, dtype=DT), gamma, out_scale, kernel_type,
                      "gamma")
    torch.testing.assert_close(K, K_ard, atol=2e-6, rtol=0)  # ARD runs in float32


# ------------------------------------------------------------------------------------------------------------------
# 4. gamma without cap, run_bo defaults and configuration
# ------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("gamma", [0.05, 25.0, 400.0])
def test_get_gpy_model_uses_gamma_as_is(gamma):
    X = torch.randn(10, 3, dtype=DT)
    M = torch.eye(3, dtype=DT)
    for kt in ("MahalanobisLaplace", "LaplaceSquared"):
        model, _ = get_gpy_model(Xtr=X, ytr=torch.randn(10, dtype=DT), M_=M, gamma_=gamma, kernel_type=kt, it=1)
        assert model.covar_module.base_kernel.gamma.item() == pytest.approx(gamma, rel=1e-5)
    model, _ = get_gpy_model(Xtr=X, ytr=torch.randn(10, dtype=DT), M_=M, gamma_=gamma, kernel_type="Matern", it=1,
                             matern_ls="gamma")
    assert model.covar_module.base_kernel.lengthscale.item() == pytest.approx(math.sqrt(3) / gamma, rel=1e-5)


def test_run_bo_defaults_and_config():
    import run_bo
    args = run_bo.build_parser().parse_args(["--kernel", "Matern"])
    assert args.matern_ls == "gamma" and args.ard_kernel == "match"
    cfg = run_bo.method_config(args, "deterministic")
    assert cfg["matern_ls"] == "gamma" and cfg["ard_kernel"] == "match" and cfg["ard_fit_kernel"] == "matern"
    assert cfg["code_rev"] == run_bo.CODE_REV
    for kt, fit in ARD_MATCH.items():
        a = run_bo.build_parser().parse_args(["--kernel", kt])
        assert run_bo.ard_fit_kernel(a) == fit
        a = run_bo.build_parser().parse_args(["--kernel", kt, "--ard_kernel", "laplace"])
        assert run_bo.ard_fit_kernel(a) == "laplace"


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
