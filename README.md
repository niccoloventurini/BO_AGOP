# BO_AGOP — Beyond Axis-Aligned Kernels

Code for the MSc thesis *"Beyond Axis-Aligned Kernels: Enhancing Kernel Learning and Application to Bayesian Optimization"*
(Niccolò Venturini Degli Esposti, EPFL / Swiss Data Science Center, 2025/2026; supervisor Dr. Paul Rolland, Prof. Guillaume Obozinski).

Standard Gaussian-process (GP) kernels with Automatic Relevance Determination (ARD) learn one length-scale per input
dimension, i.e. a **diagonal** metric. They cannot represent functions that vary along *oblique* directions
(couplings between inputs). This repository learns a **full** Mahalanobis metric `M` for the GP kernel with
**Recursive Feature Machines** (RFM, [Radhakrishnan et al., 2024](https://www.science.org/doi/10.1126/science.adi5639)),
which estimate `M` from the Average Gradient Outer Product (AGOP) of a kernel predictor, and uses the resulting GP as
surrogate in high-dimensional, low-rank Bayesian optimization (BO).

## Models

All models use a kernel of the form `k(x, x') = exp(-γ ‖x − x'‖_M)` (Laplace), `exp(-γ ‖x − x'‖²_M)` (squared
exponential) or Matérn-3/2 on the Mahalanobis distance `‖x − x'‖_M = sqrt((x − x')ᵀ M (x − x'))`.

| Name in the thesis | What it does | Code |
|---|---|---|
| **GP-ARD** (baseline) | Diagonal `M`, all hyper-parameters by maximum marginal likelihood | `utils.train_gp(..., full_metric=False)` |
| **GP-RFM** | `T = 3` RFM/AGOP iterations give a full `M` (trace-normalised, `tr(M) = d`); then a GP with that fixed `M` | `utils.RFM(ARD=False)` + `utils.get_gpy_model` |
| **GP-RFM-ARD-each-it** | Same, but after every RFM iteration the eigenvalues of `M` are re-scaled by a GP-ARD fit in the eigenbasis of `M` (eigenvectors kept) | `utils.RFM(ARD=True, each_iter=True)` + `utils.get_gpy_model` |

See Chapter 4 of the thesis (Algorithms 3 and 4) for details.

## Installation

Dependencies are managed with [uv](https://docs.astral.sh/uv/getting-started/installation/) (Python 3.11).

```bash
git clone https://github.com/niccoloventurini/BO_AGOP.git
cd BO_AGOP
uv sync
uv run python src/test_kernels.py      # quick sanity check, a few seconds on CPU
```

`uv sync` creates `.venv/` and installs the exact versions in `uv.lock`, including the package `utils` (in `src/`)
in editable mode. PyTorch is installed as the **CPU build on Windows/macOS** and the **CUDA 12.4 build on Linux**
(it also runs without a GPU). On a GPU machine check with `nvidia-smi` that the driver supports CUDA ≥ 12.4.

Run any script with `uv run python <script>`; add a dependency with `uv add <package>`.
In VS Code / Jupyter select `.venv` as interpreter / kernel.

## Quick start

```python
import numpy as np, torch
from utils import RFM, get_gpy_model

rng = np.random.default_rng(0)
d, n = 10, 300
Q, _ = np.linalg.qr(rng.standard_normal((d, d)))
X = rng.uniform(-1, 1, (n, d))
y = np.sin(X @ Q[:, 0]) + 0.05 * rng.standard_normal(n)     # varies along an oblique direction
X_test = rng.uniform(-1, 1, (200, d))

# 1) learn the metric M with RFM (numpy, float64). Inputs and targets should be standardised.
rfm = RFM(X_train=X, y_train=y, T=3, gamma=1.0, lam=1e-3, eps=1e-3,
          ARD=True, each_iter=True, kernel_type="MahalanobisLaplace")   # ARD=False -> GP-RFM
rfm.fit(trace_norm=True)

# 2) GP with fixed M (only the noise is optimised)
model, likelihood = get_gpy_model(Xtr=X, ytr=y, M_=rfm.M_rfm, gamma_=rfm.gamma,
                                  kernel_type="MahalanobisLaplace")

# 3) predictive distribution
device = next(model.parameters()).device
with torch.no_grad():
    pred = likelihood(model(torch.as_tensor(X_test, dtype=torch.float32, device=device)))
mean, std = pred.mean.cpu(), pred.stddev.cpu()
```

## Repository structure

```
src/
├── utils/                    # the library (installed as package `utils`)
│   ├── RFM_class.py          # RFM / AGOP metric learning, ARD refinement (RFM, train_rfm, train_gp_ARD)
│   ├── GP.py                 # GPyTorch kernels and models, train_gp (GP-ARD), get_gpy_model (GP with fixed M)
│   ├── synt_data.py          # synthetic data (GP samples, low-rank deterministic function), K_mah
│   ├── k_matern.py           # Matérn kernel on the Mahalanobis distance
│   ├── GPOracle.py           # GP-sample oracle for BO (consistent conditional sampling)
│   ├── kernel_alignment.py, wasserstein_func.py, scaler.py, ...
│   └── models.py, models_gp.py   # adapted from Gedon et al. (2024), MIT licence
├── RFM_behaviour/            # regression experiments (thesis Sec. 6.1)
├── BO/                       # Bayesian-optimisation experiments (thesis Sec. 6.2)
├── Visualization/            # notebooks producing the thesis figures and LaTeX tables
├── Open_ML_Dataset/          # OpenML tabular benchmark (comparison with Gedon et al., 2024)
├── comparison RF_GP/, ...    # earlier exploratory experiments
└── test_kernels.py           # checks the memory-efficient kernels against the reference formulas
```

`**/extra_test/` folders contain exploratory scripts that are not part of the thesis results.

## Reproducing the thesis experiments

Scripts are configured by the variables at the top of each file (seeds, dimensions `d`, training sizes `n`,
kernel flags `bool_Laplacian` / `bool_squared`) and are run **from the repository root**:

| Experiment (thesis) | Script |
|---|---|
| Regression, data sampled from a low-rank GP (Sec. 5.3.1, 6.1) | `src/RFM_behaviour/NLL_preproc_low_rank_3_models.py` (now `src/RFM_behaviour/run_regression.py --problems gp_sample`) |
| Regression, low-rank deterministic function (Sec. 5.3.2, 6.1) | `src/RFM_behaviour/NLL_preproc_low_rank_deterministic_3_models.py` (now `src/RFM_behaviour/run_regression.py --problems deterministic`) |
| BO on low-rank GP samples (Sec. 6.2) | `src/BO/opti_from_GP_sample_low_rank_3_mod.py` (now `src/BO/run_bo.py --problems gp_sample`) |
| BO on the low-rank deterministic function (Sec. 6.2) | `src/BO/opti_low_rank_deterministic_3_mod.py` (now `src/BO/run_bo.py --problems deterministic`) |
| Figures and tables | `src/Visualization/*.ipynb` |

Example: `uv run python src/RFM_behaviour/NLL_preproc_low_rank_deterministic_3_models.py`.
Settings used in the thesis: `d ∈ {10, 30, 50}`, rank `k = 5`, `n ∈ {20, …, 1000}`, 500 test points, 5 seeds (regression);
500 BO iterations with LogEI, surrogate refit every 20 iterations, 5 seeds (BO).

> **Known limitation (refactoring in progress):** output paths in these scripts are hard-coded Windows paths
> (`src\Fig\...`, `src\RFM_behaviour\Data\...`) and some BO scripts point to a Google-Drive folder (Colab).
> On Linux, adapt the paths before running. Generated data and figures (`src/Data`, `src/Fig`, ...) are not tracked.

## Bayesian optimisation (`src/BO/run_bo.py`)

One command-line script for both objectives (`--problems gp_sample deterministic`) replaces the two thesis BO scripts;
options, model names and defaults follow the OpenML benchmark. With `--rfm_backend numpy --y_norm thesis --oracle exact`
(and `--ard_no_noise` for gp_sample) it gives exactly the queries of the thesis scripts (checked by `src/BO/test_run_bo_equivalence.py`).
One JSON per (problem, d, kernel, tag, seed) in `src/BO/results/<problem>/d<d>/<kernel>[_<tag>]_seed<s>.json`; interrupted runs resume
where they stopped; figures with `src/BO/plot_bo.py`. BO uses n ≤ 500 points, so the CPU is enough: run with
`CUDA_VISIBLE_DEVICES=` to keep the GPU free.

```bash
CUDA_VISIBLE_DEVICES= uv run python src/BO/run_bo.py --problems deterministic --dims 10 --seeds 0 --budget 40   # smoke test
CUDA_VISIBLE_DEVICES= uv run python src/BO/run_bo.py --problems gp_sample deterministic --dims 10,30,50 --seeds 0-4
CUDA_VISIBLE_DEVICES= uv run python src/BO/run_bo.py --problems gp_sample deterministic --seeds 0-4 \
    --ard_lr 0.05 --spd_floor relative --rfm_gamma median --ard_ls_max 50 --gp_stage mle --mle_models GP-RFM --tag v2
bash src/BO/run_bo_grid.sh [run_bo.py options]          # whole grid in tmux, one window per problem x kernel
CUDA_VISIBLE_DEVICES= uv run python src/BO/bo_timing.py --dims 5,10,15 --budgets 1000,1500   # time estimate on this machine
uv run python src/BO/plot_bo.py --configs b1500
```

Options that change the method (default = thesis): the RFM/ARD options of the OpenML benchmark (`--ard_lr`,
`--ard_iters`, `--spd_floor`, `--rfm_gamma`, `--ard_ls_max`, `--gp_stage mle` with `--mle_models`), `--ard_kernel match` (ARD step with
the squared-exponential kernel when the surrogate is `LaplaceSquared`; thesis: Laplace), `--regret_grid box`.
Target normalisation: by default y is standardised at every iteration and BoTorch's `Standardize` is disabled
(hyper-parameters and posterior on the same scale, as on OpenML); `--y_norm thesis` reproduces the thesis scripts. `--ard_no_noise` reproduces the thesis
gp_sample script (noise of GP-RFM-ARD-each-it initialised at 1e-4); the default is the OpenML one.
Numerics: in gp_sample the GP oracle updates its Cholesky factor one row per query (`utils.IncrementalGPOracle`,
O(n²) per point, same values as `GPOracle` up to round-off; `--oracle exact` for the thesis oracle), and GPyTorch
stays exact above 800 points (`--max_cholesky_size 10000`; its default switches to iterative approximations).
Matern: `--matern_ls gamma` uses length-scale sqrt3/gamma in the RFM and GP-RFM models, consistent with the AGOP
gradient (with the thesis default, length-scale 1, the AGOP used the gradient of a different kernel); it also enables `--rfm_gamma median` with Matern. Results checks: `src/BO/status_bo.py`,
`src/BO/check_results.py`.
Since 2026-12-14 the GP-ARD baseline with `kernel_type='LaplaceSquared'` uses the squared distance (before: Laplace).

## Regression (`src/RFM_behaviour/run_regression.py`)

One command-line script for both data-generating processes (`--problems gp_sample deterministic`) replaces the two
thesis regression scripts; options, model names and defaults follow `run_bo.py`. With
`--data thesis --x_norm standardize --eval thesis --rfm_backend numpy --ard_kernel laplace --matern_ls one --max_cholesky_size 800`
it gives exactly the numbers of the thesis scripts run with the current `src/utils` (checked by
`src/RFM_behaviour/test_run_regression_equivalence.py`). One JSON per (problem, d, kernel, tag, seed) with all the training
sizes in `src/RFM_behaviour/results/<problem>/d<d>/<kernel>[_<tag>]_seed<s>.json`; interrupted runs resume at the first
missing n, and n can be added later. Test RMSE and NLL (also on the training points), 95 % coverage and interval length,
and diagnostics (gamma, output scale, noise, effective rank of M, alignment with the true subspace, times).

```bash
uv run python src/RFM_behaviour/run_regression.py --problems deterministic --dims 10 --seeds 0 --n_list 50,200   # smoke test
bash src/RFM_behaviour/run_regression_grid.sh --data nested --x_norm none --tag r1 [model options]                # grid in tmux
uv run python src/RFM_behaviour/status_regression.py --tag r1
uv run python src/RFM_behaviour/plot_regression.py --configs r1                     # winning maps, curves, CSV, LaTeX
```

Options that change the method (default = thesis): `--data nested` (one function and one test set per (d, seed), nested
training sets; gp_sample with the metric of the BO oracle; thesis: data drawn again for every n, so that in gp_sample the
function and the test set change with n), `--x_norm none` (raw inputs in [-1, 1]^d as in the BO; thesis: standardised),
and the RFM / ARD / MLE options of `run_bo.py`. Numerical defaults (no change of method): `--eval float64` (thesis: float32
predictions, and test points with a NaN std of GP-RFM-ARD-each-it removed for all models), `--max_cholesky_size 10000`.

## OpenML tabular benchmark

Comparison with the probabilistic-regression benchmark of
[Gedon et al., *Uncertainty Estimation with Recursive Feature Machines*, UAI 2024](https://openreview.net/forum?id=TBKLXswKnO)
(16 OpenML regression datasets of Grinsztajn et al., 2022) using **their protocol**: 70/30 train/test split with
`random_state = seed`, standardisation fitted on the training set, metrics (RMSE, NLL, 95 % coverage error,
95 % interval length) computed in the original target scale.

```bash
cd src/Open_ML_Dataset
uv run python benchmark.py --datasets wine_quality --seeds 0 --max_train 1000   # smoke test, a few minutes on CPU
uv run python benchmark.py --seeds 0-19                                         # full run (GPU recommended)
uv run python benchmark.py --seeds 0-19 --gp_stage mle                          # variant: gamma, output scale, noise by MLE
uv run python aggregate.py                                                      # tables vs. the paper
```

- `benchmark.py` writes one JSON per (dataset, model, kernel, GP stage, seed) to `results/<dataset>/`
  (metrics, timings, learned hyper-parameters, spectrum of `M`, versions). Existing files are skipped, so an
  interrupted run is resumed by launching the same command again. Failures are logged in `results/errors/`.
  `--gp_stage thesis` (default) uses `get_gpy_model` as in the thesis; `--gp_stage mle` additionally learns
  γ, the output scale and the noise by maximum likelihood with `M` fixed, like the GP baselines of the paper.
- `aggregate.py` writes `results/summary.csv`, `results/ranks.csv` (average rank per method) and
  `results/table_{nll,rmse,ce,il}.tex`, with the paper's values (`paper_results.csv`, from Appendix C.1,
  Tables 4–19) next to ours. Runs on subsampled data are ignored unless `--include_subsampled` is given.
- The RFM step runs by default with the PyTorch port `src/utils/rfm_torch.py` (GPU if available,
  `--rfm_dtype float64`), which reproduces the numpy reference `RFM_class.py` up to round-off
  (`uv run python src/test_rfm_torch.py`); `--rfm_backend numpy` uses the reference implementation.
- Datasets are downloaded from OpenML on first use and cached in `~/.openml` (`--cache_dir` to change it).

## References

- A. Radhakrishnan, D. Beaglehole, P. Pandit, M. Belkin. *Mechanism for feature learning in neural networks and
  backpropagation-free machine learning models.* Science 383 (2024).
- D. Gedon, A. Abedsoltan, T. B. Schön, M. Belkin. *Uncertainty Estimation with Recursive Feature Machines.* UAI 2024.
  Code: <https://github.com/dgedon/rfm_uncertainty> (MIT licence); parts are adapted in `src/utils/models*.py`.