"""
Second-stage fit of a GP whose metric M is fixed (learned by RFM): maximum likelihood of the remaining
hyper-parameters. Shared by the OpenML benchmark (src/Open_ML_Dataset/benchmark.py, --gp_stage mle) and the BO
script (src/BO/run_bo.py, model RFM-mle). Moved here unchanged from benchmark.py.
"""

import torch
import gpytorch


def train_mle(model, likelihood, X, y, n_iter, lr, dtype, device):
    """Optional second stage: keep M fixed, learn gamma/length-scale, output scale and noise by MLE
    (Adam + cosine annealing, as for the GP baselines of Gedon et al.)."""
    model.to(device=device, dtype=dtype)
    likelihood.to(device=device, dtype=dtype)
    X = torch.as_tensor(X, dtype=dtype, device=device)
    y = torch.as_tensor(y, dtype=dtype, device=device)
    model.set_train_data(X, y, strict=False)

    for name, p in model.named_parameters():
        p.requires_grad = "raw_tril" not in name  # the metric M itself stays fixed (raw_tril unused with M_true)
    # The fixed metric of the GP-RFM models is a buffer (M_true of MahalanobisLaplaceKernel, sqrt_M of
    # MetricTransformKernel for Matern), never a parameter: only gamma / length-scale, output scale and noise are fitted.
    for p in likelihood.parameters():
        p.requires_grad = True
    params = {id(p): p for p in list(model.parameters()) + list(likelihood.parameters()) if p.requires_grad}

    model.train(); likelihood.train()
    opt = torch.optim.Adam(params.values(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_iter, eta_min=1e-7)
    mll = gpytorch.mlls.ExactMarginalLogLikelihood(likelihood, model)
    for _ in range(n_iter):
        opt.zero_grad()
        loss = -mll(model(X), y)
        loss.backward()
        opt.step()
        sched.step()
    model.eval(); likelihood.eval()
    return float(loss.item())
