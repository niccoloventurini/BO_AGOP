"""
OpenML tabular regression benchmark for GP-RFM and GP-RFM-ARD-each-it.

Follows the protocol of Gedon et al., "Uncertainty Estimation with Recursive Feature Machines" (UAI 2024),
https://github.com/dgedon/rfm_uncertainty (MIT licence), so that our numbers can be compared with their
Tables 1-2 / Appendix C.1 without re-running their baselines:

- the 16 OpenML regression datasets of Grinsztajn et al. (2022);
- train/test split 70/30 with sklearn's train_test_split(random_state=seed);
- X and y standardised with StandardScaler fitted on the training set;
- predictive mean and std (including observation noise) mapped back to the original scale of y;
- RMSE, NLL (Gaussian), 95 % coverage error and 95 % interval length, same formulas as their utils.py.

One JSON file is written per (dataset, model, kernel, gp_stage, seed); existing files are skipped, so an
interrupted run can simply be restarted. The JSON also contains the metrics computed separately on the test points
that have / do not have an exact duplicate (identical features) in the training set. With --save_predictions the
per-point predictions are saved next to the JSON (.npz). The console output is also written to logs/.

Examples (from src/Open_ML_Dataset):
    uv run python benchmark.py --datasets wine_quality --seeds 0 --max_train 1000          # CPU smoke test
    uv run python benchmark.py --seeds 0-19                                                # everything
    uv run python benchmark.py --datasets cpu_act pol --seeds 0-4 --gp_stage mle
"""

from __future__ import annotations

import os

# Less fragmentation of GPU memory (must be set before CUDA is initialised). On MIG GPUs an out-of-memory error
# can surface as "NVML_SUCCESS == r INTERNAL ASSERT FAILED ... CUDACachingAllocator".
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
import gc
import datetime
import json
import sys
import platform
import subprocess
import time
import traceback
import warnings
from pathlib import Path

import numpy as np
import torch
import gpytorch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from utils import RFM, get_gpy_model
from utils.rfm_torch import RFMTorch

warnings.filterwarnings("ignore", message="optimizer contains a parameter group with duplicate parameters")
warnings.filterwarnings("ignore", category=gpytorch.utils.warnings.GPInputWarning)

HERE = Path(__file__).resolve().parent

# OpenML ids of the benchmark (same as data_tabular_benchmark.py in the paper's repository).
DATASETS = {
    "cpu_act": 44132,
    "pol": 44133,
    "elevators": 44134,
    "isolet": 44135,
    "wine_quality": 44136,
    "Ailerons": 44137,
    "houses": 44138,
    "house_16H": 44139,
    "Brazilian_houses": 44141,
    "Bike_Sharing_Demand": 44142,
    "house_sales": 44144,
    "sulfur": 44145,
    "MiamiHousing2016": 44147,
    "superconduct": 44148,
    "california": 44025,
    "fifa": 44026,
}

# Our models: RFM options (see thesis, Sec. 4.1-4.2).
MODELS = {
    "GP-RFM": dict(ARD=False, each_iter=False),
    "GP-RFM-ARD-each-it": dict(ARD=True, each_iter=True),
}

Z95 = 1.959963984540054  # standard normal quantile 0.975


# ----------------------------------------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------------------------------------
def load_openml(name: str):
    import openml

    ds = openml.datasets.get_dataset(DATASETS[name], download_data=True, download_qualities=False,
                                     download_features_meta_data=False)
    X, y, _, _ = ds.get_data(dataset_format="dataframe", target=ds.default_target_attribute)
    return X.to_numpy(dtype=np.float64), y.to_numpy(dtype=np.float64), ds.name


def split_and_scale(X, y, seed, max_train=None, max_test=None):
    """Paper protocol: 70/30 split with random_state=seed, scalers fitted on the training set."""
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=seed)
    rng = np.random.default_rng(seed)
    if max_train is not None and len(y_tr) > max_train:  # only for quick tests
        idx = rng.choice(len(y_tr), max_train, replace=False)
        X_tr, y_tr = X_tr[idx], y_tr[idx]
    if max_test is not None and len(y_te) > max_test:
        idx = rng.choice(len(y_te), max_test, replace=False)
        X_te, y_te = X_te[idx], y_te[idx]

    # test points whose features appear identically in the training set (raw features, before scaling)
    train_rows = {row.tobytes() for row in np.ascontiguousarray(X_tr)}
    dup = np.array([row.tobytes() in train_rows for row in np.ascontiguousarray(X_te)], dtype=bool)

    x_scaler = StandardScaler().fit(X_tr)
    y_scaler = StandardScaler().fit(y_tr.reshape(-1, 1))
    X_tr, X_te = x_scaler.transform(X_tr), x_scaler.transform(X_te)
    y_tr_s = y_scaler.transform(y_tr.reshape(-1, 1)).ravel()
    return X_tr, y_tr_s, X_te, y_te, y_scaler, dup


# ----------------------------------------------------------------------------------------------------------
# Metrics (original scale), same definitions as utils.py of Gedon et al.
# ----------------------------------------------------------------------------------------------------------
def compute_metrics(y_true, mean, std):
    y_true, mean, std = (np.asarray(a, dtype=np.float64) for a in (y_true, mean, std))
    rmse = np.sqrt(np.mean((mean - y_true) ** 2))
    nll = np.mean(0.5 * np.log(2 * np.pi * std**2) + 0.5 * ((y_true - mean) / std) ** 2)
    inside = (y_true > mean - Z95 * std) & (y_true < mean + Z95 * std)
    return {
        "RMSE": float(rmse),
        "NLL": float(nll),
        "CE": float(abs(inside.mean() - 0.95)),
        "IL": float(np.mean(2 * Z95 * std)),
        "coverage": float(inside.mean()),
    }


# ----------------------------------------------------------------------------------------------------------
# Model
# ----------------------------------------------------------------------------------------------------------
def train_mle(model, likelihood, X, y, n_iter, lr, dtype, device):
    """Optional second stage: keep M fixed, learn gamma/length-scale, output scale and noise by MLE
    (Adam + cosine annealing, as for the GP baselines of Gedon et al.)."""
    model.to(device=device, dtype=dtype)
    likelihood.to(device=device, dtype=dtype)
    if hasattr(model, "sqrt_M"):
        model.sqrt_M = model.sqrt_M.to(device=device, dtype=dtype)
    X = torch.as_tensor(X, dtype=dtype, device=device)
    y = torch.as_tensor(y, dtype=dtype, device=device)
    model.set_train_data(X, y, strict=False)

    for name, p in model.named_parameters():
        p.requires_grad = "raw_tril" not in name  # the metric M itself stays fixed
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


@torch.no_grad()
def predict(model, likelihood, X, dtype, device, batch=2048):
    model.to(device=device, dtype=dtype)
    likelihood.to(device=device, dtype=dtype)
    if hasattr(model, "sqrt_M"):
        model.sqrt_M = model.sqrt_M.to(device=device, dtype=dtype)
    model.eval(); likelihood.eval()
    means, stds = [], []
    for i in range(0, len(X), batch):
        xb = torch.as_tensor(X[i:i + batch], dtype=dtype, device=device)
        pred = likelihood(model(xb))  # predictive distribution of y (includes noise)
        means.append(pred.mean.cpu().numpy())
        stds.append(pred.stddev.cpu().numpy())
    return np.concatenate(means), np.concatenate(stds)


def kernel_hparams(model, likelihood):
    out = {"noise": float(likelihood.noise.detach().cpu().item())}
    ck = model.covar_module
    if hasattr(ck, "outputscale"):
        out["outputscale"] = float(ck.outputscale.detach().cpu().item())
    base = getattr(ck, "base_kernel", None)
    if base is not None and hasattr(base, "gamma"):
        out["gamma"] = float(base.gamma.detach().cpu().item())
    if base is not None and getattr(base, "lengthscale", None) is not None:
        out["lengthscale"] = float(base.lengthscale.detach().cpu().mean().item())
    return out


def free_gpu_memory():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def run_one(name, X, y, seed, model_name, args, device, dtype):
    X_tr, y_tr, X_te, y_te, y_scaler, dup = split_and_scale(X, y, seed, args.max_train, args.max_test)
    np.random.seed(seed); torch.manual_seed(seed)
    t0 = time.perf_counter()

    # 1) metric M via RFM / AGOP: numpy reference (CPU) or torch port (CPU/GPU, same results in float64)
    rfm_kw = dict(X_train=X_tr, y_train=y_tr, T=args.rfm_iters, gamma=1.0, lam=args.lam, kernel_type=args.kernel,
                  **MODELS[model_name])
    if args.rfm_backend == "numpy":
        if (args.ard_lr, args.ard_iters, args.spd_floor, args.rfm_gamma, args.ard_ls_max) != (0.001, 100, "absolute", "fixed", 5.0):
            raise ValueError("--ard_lr/--ard_iters/--spd_floor/--rfm_gamma/--ard_ls_max need --rfm_backend torch")
        rfm = RFM(norm_control=False, eps=1e-3, **rfm_kw)
    else:
        rfm = RFMTorch(dtype=torch.float64 if args.rfm_dtype == "float64" else torch.float32, device=device,
                       ard_iters=args.ard_iters, ard_lr=args.ard_lr, spd_floor=args.spd_floor,
                       gamma_mode=args.rfm_gamma, ard_ls_bounds=(0.05, args.ard_ls_max), **rfm_kw)
    rfm.fit(trace_norm=True)
    free_gpu_memory()
    t1 = time.perf_counter()

    # 2) GP with fixed M, gamma and output scale as given by the RFM step (thesis: frozen, noise learned).
    #    Output scale: 1 for GP-RFM; the value learned by the ARD step for GP-RFM-ARD-each-it.
    model, likelihood = get_gpy_model(Xtr=X_tr, ytr=y_tr, M_=rfm.M_rfm, gamma_=float(rfm.gamma),
                                      var_=float(rfm.output_scale),
                                      no_noise=False, kernel_type=args.kernel, trace_norm=True,
                                      it=args.gp_iters)
    final_loss = None
    if args.gp_stage == "mle":
        final_loss = train_mle(model, likelihood, X_tr, y_tr, args.mle_iters, args.mle_lr, dtype, device)
    free_gpu_memory()
    t2 = time.perf_counter()

    # 3) prediction, back to the original scale of y
    mean_s, std_s = predict(model, likelihood, X_te, dtype, device)
    mean = y_scaler.inverse_transform(mean_s.reshape(-1, 1)).ravel()
    std = std_s * y_scaler.scale_[0]
    t3 = time.perf_counter()

    eig = np.linalg.eigvalsh(np.asarray(rfm.M_rfm, dtype=np.float64))
    by_dup = {}
    for key, mask in (("with_duplicate", dup), ("without_duplicate", ~dup)):
        by_dup[key] = {**compute_metrics(y_te[mask], mean[mask], std[mask]), "n": int(mask.sum())} if mask.any() else None
    predictions = {"y_true": y_te, "mean": mean, "std": std, "duplicate_in_train": dup}
    return {
        "metrics": compute_metrics(y_te, mean, std),
        "metrics_by_duplicate": by_dup,
        "fraction_test_with_duplicate": float(dup.mean()),
        "time": {"rfm": t1 - t0, "gp": t2 - t1, "predict": t3 - t2, "total": t3 - t0},
        "n_train": int(len(y_tr)), "n_test": int(len(y_te)), "d": int(X_tr.shape[1]),
        "rfm_gamma": float(rfm.gamma),
        "rfm_output_scale": float(rfm.output_scale),
        "rfm_diagnostics": getattr(rfm, "diagnostics", None),
        "M_eigenvalues": eig[::-1].tolist(),
        "M_effective_rank": float(eig.sum() ** 2 / (eig**2).sum()),
        "kernel_hparams": kernel_hparams(model, likelihood),
        "final_mll_loss": final_loss,
    }, predictions


# ----------------------------------------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------------------------------------
class Tee:
    """Write everything printed to the console also to a log file."""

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


def parse_seeds(s: str):
    seeds = []
    for part in s.split(","):
        if "-" in part:
            a, b = part.split("-")
            seeds += list(range(int(a), int(b) + 1))
        else:
            seeds.append(int(part))
    return seeds


def git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=HERE,
                                       stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        return None


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--datasets", nargs="+", default=["all"], help=f"'all' or any of: {' '.join(DATASETS)}")
    p.add_argument("--seeds", default="0", help="e.g. '0-19' or '0,3,7'")
    p.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    p.add_argument("--kernel", default="MahalanobisLaplace", choices=["MahalanobisLaplace", "LaplaceSquared", "Matern"])
    p.add_argument("--gp_stage", default="thesis", choices=["thesis", "mle"],
                   help="thesis: get_gpy_model as in the thesis (gamma, output scale frozen); "
                        "mle: additionally learn gamma/length-scale, output scale and noise with M fixed")
    p.add_argument("--rfm_iters", type=int, default=3)
    p.add_argument("--lam", type=float, default=1e-3, help="ridge of the RFM kernel solves")
    p.add_argument("--rfm_backend", default="torch", choices=["torch", "numpy"],
                   help="torch: utils/rfm_torch.py (GPU if available); numpy: utils/RFM_class.py (thesis reference)")
    p.add_argument("--rfm_dtype", default="float64", choices=["float32", "float64"], help="dtype of the torch RFM")
    p.add_argument("--ard_lr", type=float, default=0.001, help="Adam learning rate of the ARD step (train_gp_ARD)")
    p.add_argument("--ard_iters", type=int, default=100, help="max Adam steps of the ARD step (early stopping, patience 30)")
    p.add_argument("--spd_floor", default="absolute", choices=["absolute", "relative"],
                   help="SPD safeguard after the AGOP: absolute thresholds (thesis) or relative to the largest eigenvalue")
    p.add_argument("--rfm_gamma", default="fixed", choices=["fixed", "median"],
                   help="bandwidth during the RFM iterations: fixed gamma = 1 (thesis) or median heuristic under M")
    p.add_argument("--ard_ls_max", type=float, default=5.0, help="upper bound of the ARD length-scale (thesis: 5)")
    p.add_argument("--tag", default="", help="label appended to file names and method names (e.g. 'ardlr0.01')")
    p.add_argument("--gp_iters", type=int, default=75, help="noise-fitting iterations in get_gpy_model")
    p.add_argument("--mle_iters", type=int, default=250)
    p.add_argument("--mle_lr", type=float, default=0.01)
    p.add_argument("--dtype", default="float64", choices=["float32", "float64"],
                   help="dtype of the MLE stage and of the prediction (float32 on consumer GPUs)")
    p.add_argument("--exact", action="store_true",
                   help="force Cholesky in GPyTorch for any n (default: GPyTorch's CG for n > 800, as in the paper)")
    p.add_argument("--max_train", type=int, default=None, help="subsample the training set (quick tests only)")
    p.add_argument("--max_test", type=int, default=None, help="subsample the test set (quick tests only)")
    p.add_argument("--out_dir", default=str(HERE / "results"))
    p.add_argument("--log_dir", default=str(HERE / "logs"), help="console output is also written here")
    p.add_argument("--save_predictions", action="store_true",
                   help="save per-point test predictions (y_true, mean, std, duplicate flag) as .npz next to the JSON")
    p.add_argument("--cache_dir", default=None, help="OpenML cache directory (default: ~/.openml)")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    if args.cache_dir:
        import openml
        openml.config.set_root_cache_directory(args.cache_dir)

    names = list(DATASETS) if args.datasets == ["all"] else args.datasets
    unknown = set(names) - set(DATASETS)
    if unknown:
        p.error(f"unknown datasets: {sorted(unknown)}")
    seeds = parse_seeds(args.seeds)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float64 if args.dtype == "float64" else torch.float32
    out_dir = Path(args.out_dir)
    stamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    sys.stdout = Tee(Path(args.log_dir) / f"benchmark_{stamp}.txt")
    print("command: " + " ".join(sys.argv), flush=True)
    tag = ("" if (args.max_train is None and args.max_test is None) else f"_sub{args.max_train}-{args.max_test}") \
        + (f"_{args.tag}" if args.tag else "")
    print(f"device={device}  datasets={len(names)}  seeds={seeds}  models={args.models}  "
          f"kernel={args.kernel}  gp_stage={args.gp_stage}  rfm={args.rfm_backend}/{args.rfm_dtype}  "
          f"ard_lr={args.ard_lr}  ard_iters={args.ard_iters}  spd_floor={args.spd_floor}  rfm_gamma={args.rfm_gamma}  "
          f"ard_ls_max={args.ard_ls_max}  tag={args.tag!r}", flush=True)

    env = {"torch": torch.__version__, "gpytorch": gpytorch.__version__, "python": platform.python_version(),
           "device": str(device), "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
           "git_commit": git_commit()}

    with gpytorch.settings.max_cholesky_size(10**9 if args.exact else 800):
        for name in names:
            todo = [(s, m) for s in seeds for m in args.models
                    if args.overwrite or not (out_dir / name / f"{m}_{args.kernel}_{args.gp_stage}{tag}_seed{s}.json").exists()]
            if not todo:
                print(f"[{name}] all runs already done", flush=True)
                continue
            X, y, openml_name = load_openml(name)
            print(f"[{name}] n={len(y)} d={X.shape[1]}  runs to do: {len(todo)}", flush=True)
            for seed, model_name in todo:
                fname = out_dir / name / f"{model_name}_{args.kernel}_{args.gp_stage}{tag}_seed{seed}.json"
                fname.parent.mkdir(parents=True, exist_ok=True)
                try:
                    res, preds = run_one(name, X, y, seed, model_name, args, device, dtype)
                except Exception:
                    err = out_dir / "errors" / (fname.stem + f"_{name}.txt")
                    err.parent.mkdir(parents=True, exist_ok=True)
                    err.write_text(traceback.format_exc())
                    print(f"  {model_name:20s} seed={seed:2d}  FAILED (see {err})", flush=True)
                    continue
                res.update({"dataset": name, "openml_id": DATASETS[name], "openml_name": openml_name,
                            "model": model_name, "kernel": args.kernel, "gp_stage": args.gp_stage, "seed": seed, "tag": args.tag,
                            "subsampled": args.max_train is not None or args.max_test is not None, "config": vars(args), "env": env})
                fname.write_text(json.dumps(res, indent=1))
                if args.save_predictions:
                    np.savez_compressed(fname.with_suffix(".npz"), **preds)
                m, nd = res["metrics"], res["metrics_by_duplicate"]["without_duplicate"]
                nll_nd = f"{nd['NLL']:.4f}" if nd else "--"
                print(f"  {model_name:20s} seed={seed:2d}  RMSE={m['RMSE']:.4g}  NLL={m['NLL']:.4f}  "
                      f"CE={m['CE']:.4f}  IL={m['IL']:.4g}  | dup={res['fraction_test_with_duplicate']:.0%} "
                      f"NLL(no dup)={nll_nd}  time={res['time']['total']:.1f}s", flush=True)
                free_gpu_memory()


if __name__ == "__main__":
    main()