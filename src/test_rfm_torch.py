"""
Compare the torch RFM (utils.rfm_torch.RFMTorch) with the numpy reference (utils.RFM).

For each configuration: relative difference of the learned metric M, of gamma and of the RFM predictions on
test points, in float64 and float32. Run from src/:  uv run python test_rfm_torch.py  [--n 1500] [--device cuda]
"""
import argparse
import time
import warnings

import numpy as np
import torch

from utils import RFM
from utils.rfm_torch import RFMTorch

warnings.filterwarnings("ignore")


def make_data(n, d, seed=0, n_test=500):
    rng = np.random.default_rng(seed)
    Q, _ = np.linalg.qr(rng.standard_normal((d, d)))
    X = rng.standard_normal((n + n_test, d))
    y = np.sin(X @ Q[:, 0]) + 0.5 * (X @ Q[:, 1]) ** 2 + 0.1 * rng.standard_normal(n + n_test)
    X[: n // 10] = X[n // 10: 2 * (n // 10)]            # 10 % duplicated rows, as in tabular data
    y[: n // 10] = y[n // 10: 2 * (n // 10)]
    y = (y - y[:n].mean()) / y[:n].std()
    return X[:n], y[:n], X[n:]


def rel(a, b):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    return np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-300)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1200)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    configs = [
        ("MahalanobisLaplace", False, False, 11),
        ("MahalanobisLaplace", True, True, 11),
        ("MahalanobisLaplace", True, False, 11),
        ("MahalanobisLaplace", False, False, 30),
        ("LaplaceSquared", False, False, 11),
        ("Matern", False, False, 11),
    ]
    print(f"n={args.n}  device={args.device or ('cuda' if torch.cuda.is_available() else 'cpu')}")
    print(f"{'kernel':20s} {'ARD':>5s} {'each':>5s} {'d':>3s} | {'dtype':8s} {'rel dM':>9s} {'d gamma':>9s} "
          f"{'rel dpred':>9s} | {'t numpy':>8s} {'t torch':>8s}")
    worst64 = 0.0
    for kernel, ard, each, d in configs:
        X, y, Xt = make_data(args.n, d)
        kw = dict(T=3, gamma=1.0, lam=1e-3, ARD=ard, each_iter=each, kernel_type=kernel)
        t0 = time.perf_counter()
        ref = RFM(X_train=X, y_train=y, eps=1e-3, norm_control=False, **kw)
        ref.fit(trace_norm=True)
        t_np = time.perf_counter() - t0
        p_ref = ref.predict(Xt)
        for dtype in (torch.float64, torch.float32):
            t0 = time.perf_counter()
            m = RFMTorch(X_train=X, y_train=y, dtype=dtype, device=args.device, **kw).fit(trace_norm=True)
            t_t = time.perf_counter() - t0
            m.dtype = torch.float64  # evaluate predictions in float64 to isolate the error of the fit
            dM, dg, dp = rel(m.M_rfm, ref.M_rfm), abs(m.gamma - ref.gamma), rel(m.predict(Xt), p_ref)
            if dtype == torch.float64:
                worst64 = max(worst64, dM, dp)
            print(f"{kernel:20s} {str(ard):>5s} {str(each):>5s} {d:3d} | {str(dtype)[6:]:8s} {dM:9.1e} {dg:9.1e} "
                  f"{dp:9.1e} | {t_np:8.2f} {t_t:8.2f}")
    print(f"\nworst relative difference in float64: {worst64:.1e}")


if __name__ == "__main__":
    main()
