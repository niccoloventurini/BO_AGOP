import numpy as np
import torch
import os
import gpytorch
import random
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
from matplotlib.colors import TwoSlopeNorm
import matplotlib.transforms as mtransforms
from utils import create_synth_joint, K_mah, kernel_alignment, kernel_alignment_centered, RFM, train_gp, kernel_alignment_yy, kernel_alignment_yy_centered 
from concurrent.futures import ProcessPoolExecutor

"""
Curse of Dimensionality Analysis Module
========================================

This module contains utility functions for analyzing the performance of different 
metric-learning methods (RFM and GP-based) as a function of training set size and 
dimensionality. It focuses on understanding how these methods scale with the "curse 
of dimensionality."

Main Functions
--------------

synthetic_over_n(list_n, test_n=750, T=10, T_gp=1000, norm_control=False, dim=100)
    Runs synthetic experiments over different training sizes to compare RFM 
    (Recursive Feature Machines), and ARD variants against GP (Gaussian 
    Process) diagonal and full metric-learning approaches. Computes RMSE and 
    kernel alignment metrics, saves visualizations and results.

gen_over_n(list_n, desc, test_n=750, T=10, T_gp=1000, norm_control=False, dim=100)
    Runs experiments on different target problems (cubic, fstar, randmat) over 
    varying training set sizes. Compares RFM and GP methods, computes kernel 
    alignment metrics with outputs, and saves diagnostic plots.

Helper Functions
----------------

f_cubic(X)
    Cubic test function: f(x) = 5*x1^3 + 2*x11^2 + 10*x21 
    (adapts to available dimensions).

fstar(X)
    Indicator-based test function: f(x) = x1 * x10 * 1_{x50 > 0} 
    (adapts to available dimensions).

randmat(X)
    Random matrix projection function: projects inputs through random coefficients 
    (number of dimensions depends on input size).

Metrics Computed
----------------

- RMSE: Root Mean Squared Error on held-out test set
- Kernel Alignment: Similarity between learned and true kernel matrices
- Centered Kernel Alignment: Alignment after centering both kernels
- Kernel Alignment yy: Alignment weighted by target variable correlations
- Centered Kernel Alignment yy: Centered variant with target weighting

Output Structure
----------------

Results are saved to src/Fig/curse_of_dimensionality/d_{dim}/ in subdirectories:
- synth_data/: Heatmaps of learned metric matrices M
- RMSE/: RMSE comparison plots and .npy data arrays
- alignment/: Kernel alignment metric plots and .npy data arrays
- cubic/, fstar/, randmat/: Problem-specific metric visualizations

Dependencies
------------

- numpy, torch, gpytorch: Numerical and deep learning libraries
- matplotlib: Visualization
- utils: Custom module with RFM, train_gp, kernel_alignment functions
"""





def synthetic_over_n(list_n, test_n=750, T=10, T_gp=1000, norm_control=False, dim=100):
    """
    Run synthetic experiments over different training sizes (list_n) to compare
    RFM and GP metric-learning methods.

    For each n the function:
    - reuses a full synthetic dataset (max(list_n)) and slices the first n rows,
    - fits RFM variants (baseline, full, ARD) and GP variants (diag/full),
    - computes RMSE on a held-out test set and several kernel-alignments
      (centered/uncentered and with y),
    - saves metric visualizations (PNGs) and aggregated numeric results (.npy)
      under src/Fig/curse_of_dimensionality/d_{dim}/.

    Parameters
    ----------
    list_n : sequence[int]
        Numbers of training points to evaluate.
    test_n : int, default=750
    T : int, default=10
    T_gp : int, default=1000
    norm_control : bool, default=False
    dim : int, default=100

    Notes
    -----
    - Sets np.random.seed(0) and torch.manual_seed(0) for reproducibility.
    - Creates output directories and may overwrite existing files.
    - Can be computationally expensive for large n, dim, or T_gp.

    Returns
    -------
    None
    """


    # set the seed
    np.random.seed(0)
    torch.manual_seed(0)

    os.makedirs(f"src/Fig/curse_of_dimensionality/d_{dim}/synth_data", exist_ok=True)
    os.makedirs(f"src/Fig/curse_of_dimensionality/d_{dim}/RMSE", exist_ok=True)
    os.makedirs(f"src/Fig/curse_of_dimensionality/d_{dim}/alignment", exist_ok=True)

    os.makedirs(f"src/Fig/curse_of_dimensionality/d_{dim}/alignment", exist_ok=True)
    os.makedirs(f"src/Fig/curse_of_dimensionality/d_{dim}/RMSE", exist_ok=True)

    list_rmse_rfm_rot = []
    list_rmse_rfm_rot_ARD = []
    list_rmse_rfm_rot_base = []
    list_rmse_rfm_align = []
    list_rmse_rfm_align_ARD = []
    list_rmse_rfm_align_base = []
    list_rmse_gp_rot = []
    list_rmse_gp_rot_full = []
    list_rmse_gp_align = []
    list_rmse_gp_align_full = []

    list_align_centered_rfm_rot = []
    list_align_centered_rfm_rot_ARD = []
    list_align_centered_rfm_align = []
    list_align_centered_rfm_align_ARD = []
    list_align_centered_rfm_rot_base = []
    list_align_centered_rfm_align_base = []
    list_align_centered_gp_rot = []
    list_align_centered_gp_rot_full = []
    list_align_centered_gp_align = []
    list_align_centered_gp_align_full = []

    list_align_rfm_rot = []
    list_align_rfm_rot_ARD = []
    list_align_rfm_align = []
    list_align_rfm_align_ARD = []
    list_align_rfm_rot_base = []
    list_align_rfm_align_base = []
    list_align_gp_rot = []
    list_align_gp_rot_full = []
    list_align_gp_align = []
    list_align_gp_align_full = []

    # align with yy
    list_align_yy_rfm_rot = []
    list_align_yy_rfm_rot_ARD = []
    list_align_yy_rfm_align = []
    list_align_yy_rfm_align_ARD = []
    list_align_yy_rfm_rot_base = []
    list_align_yy_rfm_align_base = []
    list_align_yy_gp_rot = []
    list_align_yy_gp_rot_full = []
    list_align_yy_gp_align = []
    list_align_yy_gp_align_full = []

    list_align_centered_yy_rfm_rot = []
    list_align_centered_yy_rfm_rot_ARD = []
    list_align_centered_yy_rfm_align = []
    list_align_centered_yy_rfm_align_ARD = []
    list_align_centered_yy_rfm_rot_base = []
    list_align_centered_yy_rfm_align_base = []
    list_align_centered_yy_gp_rot = []
    list_align_centered_yy_gp_rot_full = []
    list_align_centered_yy_gp_align = []
    list_align_centered_yy_gp_align_full = []


    # create the train and test data outside the loop with the highest n, then just select the first n points for each n in list_n
    X_train_rot_full, y_train_rot_full, X_test_rot, y_test_rot, M_true_rot = create_synth_joint(
        n=int(max(list_n)), d=dim, m_test=test_n, gamma=1, var=1.0, rotate=True, seed=0
    )
    X_train_align_full, y_train_align_full, X_test_align, y_test_align, M_true_align = create_synth_joint(
        n=int(max(list_n)), d=dim, m_test=test_n, gamma=1, var=1.0, rotate=False, seed=0
    )

    K_true_rot = K_mah(X1=X_train_rot_full, X2=X_train_rot_full, M=M_true_rot, gamma=1, var=1.0)  
    K_true_align = K_mah(X1=X_train_align_full, X2=X_train_align_full, M=M_true_align, gamma=1, var=1.0)

    for n in list_n:
        print(f"Number of training points: {n}")

        X_train_rot = X_train_rot_full[:n, :]
        y_train_rot = y_train_rot_full[:n]
        X_train_align = X_train_align_full[:n, :]
        y_train_align = y_train_align_full[:n]

        model_rfm_rot_base = RFM(
            X_train=X_train_rot, y_train=y_train_rot.flatten(), T = T, gamma=1.0, eps=1e-3, lam=1e-3, K_true=None, norm_control=norm_control, baseline=True, ARD=False
        )
        model_rfm_rot = RFM(
            X_train=X_train_rot, y_train=y_train_rot.flatten(), T = T, gamma=1.0, eps=1e-3, lam=1e-3, K_true=None, norm_control=norm_control, baseline=False, ARD=False
        )
        model_rfm_rot_ARD = RFM(
            X_train=X_train_rot, y_train=y_train_rot.flatten(), T = T, gamma=1.0, eps=1e-3, lam=1e-3, K_true=None, norm_control=norm_control, baseline=False, ARD=True
        )
        model_rfm_align_base = RFM(
            X_train=X_train_align, y_train=y_train_align.flatten(), T = T, gamma=1.0, eps=1e-3, lam=1e-3, K_true=None, norm_control=norm_control, baseline=True, ARD=False
        )
        model_rfm_align = RFM(
            X_train=X_train_align, y_train=y_train_align.flatten(), T = T, gamma=1.0, eps=1e-3, lam=1e-3, K_true=None, norm_control=norm_control, baseline=False, ARD=False
        )
        model_rfm_align_ARD = RFM(
            X_train=X_train_align, y_train=y_train_align.flatten(), T = T, gamma=1.0, eps=1e-3, lam=1e-3, K_true=None, norm_control=norm_control, baseline=False, ARD=True
        )

        model_rfm_rot_base.fit()
        model_rfm_rot.fit()
        model_rfm_rot_ARD.fit()
        model_rfm_align_base.fit()
        model_rfm_align.fit()
        model_rfm_align_ARD.fit()

        list_rmse_rfm_rot_base.append(model_rfm_rot_base.rmse(X_test_rot, y_test_rot.flatten()))
        list_rmse_rfm_rot.append(model_rfm_rot.rmse(X_test_rot, y_test_rot.flatten()))
        list_rmse_rfm_rot_ARD.append(model_rfm_rot_ARD.rmse(X_test_rot, y_test_rot.flatten()))
        list_rmse_rfm_align_base.append(model_rfm_align_base.rmse(X_test_align, y_test_align.flatten()))
        list_rmse_rfm_align.append(model_rfm_align.rmse(X_test_align, y_test_align.flatten()))
        list_rmse_rfm_align_ARD.append(model_rfm_align_ARD.rmse(X_test_align, y_test_align.flatten()))

        list_align_centered_rfm_rot_base.append(kernel_alignment_centered(K1=K_true_rot, K2=K_mah(X1=X_train_rot_full, X2=X_train_rot_full, M=model_rfm_rot_base.M_rfm, gamma=model_rfm_rot_base.gamma, var=1.0)))
        list_align_centered_rfm_rot_ARD.append(kernel_alignment_centered(K1=K_true_rot, K2=K_mah(X1=X_train_rot_full, X2=X_train_rot_full, M=model_rfm_rot_ARD.M_rfm, gamma=model_rfm_rot_ARD.gamma, var=1.0)))
        list_align_centered_rfm_rot.append(kernel_alignment_centered(K1=K_true_rot, K2=K_mah(X1=X_train_rot_full, X2=X_train_rot_full, M=model_rfm_rot.M_rfm, gamma=model_rfm_rot.gamma, var=1.0)))
        list_align_centered_rfm_align_base.append(kernel_alignment_centered(K1=K_true_align, K2=K_mah(X1=X_train_align_full, X2=X_train_align_full, M=model_rfm_align_base.M_rfm, gamma=model_rfm_align_base.gamma, var=1.0)))
        list_align_centered_rfm_align_ARD.append(kernel_alignment_centered(K1=K_true_align, K2=K_mah(X1=X_train_align_full, X2=X_train_align_full, M=model_rfm_align_ARD.M_rfm, gamma=model_rfm_align_ARD.gamma, var=1.0)))
        list_align_centered_rfm_align.append(kernel_alignment_centered(K1=K_true_align, K2=K_mah(X1=X_train_align_full, X2=X_train_align_full, M=model_rfm_align.M_rfm, gamma=model_rfm_align.gamma, var=1.0)))

        list_align_rfm_rot_base.append(kernel_alignment(K1=K_true_rot, K2=K_mah(X1=X_train_rot_full, X2=X_train_rot_full, M=model_rfm_rot_base.M_rfm, gamma=model_rfm_rot_base.gamma, var=1.0)))
        list_align_rfm_rot_ARD.append(kernel_alignment(K1=K_true_rot, K2=K_mah(X1=X_train_rot_full, X2=X_train_rot_full, M=model_rfm_rot_ARD.M_rfm, gamma=model_rfm_rot_ARD.gamma, var=1.0)))
        list_align_rfm_rot.append(kernel_alignment(K1=K_true_rot, K2=K_mah(X1=X_train_rot_full, X2=X_train_rot_full, M=model_rfm_rot.M_rfm, gamma=model_rfm_rot.gamma, var=1.0)))
        list_align_rfm_align_base.append(kernel_alignment(K1=K_true_align, K2=K_mah(X1=X_train_align_full, X2=X_train_align_full, M=model_rfm_align_base.M_rfm, gamma=model_rfm_align_base.gamma, var=1.0)))
        list_align_rfm_align_ARD.append(kernel_alignment(K1=K_true_align, K2=K_mah(X1=X_train_align_full, X2=X_train_align_full, M=model_rfm_align_ARD.M_rfm, gamma=model_rfm_align_ARD.gamma, var=1.0)))
        list_align_rfm_align.append(kernel_alignment(K1=K_true_align, K2=K_mah(X1=X_train_align_full, X2=X_train_align_full, M=model_rfm_align.M_rfm, gamma=model_rfm_align.gamma, var=1.0)))

        list_align_yy_rfm_rot_base.append(kernel_alignment_yy(y=y_train_rot_full, K1=K_mah(X1=X_train_rot_full, X2=X_train_rot_full, M=model_rfm_rot_base.M_rfm, gamma=model_rfm_rot_base.gamma, var=1.0)))
        list_align_yy_rfm_rot_ARD.append(kernel_alignment_yy(y=y_train_rot_full, K1=K_mah(X1=X_train_rot_full, X2=X_train_rot_full, M=model_rfm_rot_ARD.M_rfm, gamma=model_rfm_rot_ARD.gamma, var=1.0)))
        list_align_yy_rfm_rot.append(kernel_alignment_yy(y=y_train_rot_full, K1=K_mah(X1=X_train_rot_full, X2=X_train_rot_full, M=model_rfm_rot.M_rfm, gamma=model_rfm_rot.gamma, var=1.0)))
        list_align_yy_rfm_align_base.append(kernel_alignment_yy(y=y_train_align_full, K1=K_mah(X1=X_train_align_full, X2=X_train_align_full, M=model_rfm_align_base.M_rfm, gamma=model_rfm_align_base.gamma, var=1.0)))
        list_align_yy_rfm_align_ARD.append(kernel_alignment_yy(y=y_train_align_full, K1=K_mah(X1=X_train_align_full, X2=X_train_align_full, M=model_rfm_align_ARD.M_rfm, gamma=model_rfm_align_ARD.gamma, var=1.0)))
        list_align_yy_rfm_align.append(kernel_alignment_yy(y=y_train_align_full, K1=K_mah(X1=X_train_align_full, X2=X_train_align_full, M=model_rfm_align.M_rfm, gamma=model_rfm_align.gamma, var=1.0)))

        list_align_centered_yy_rfm_rot_base.append(kernel_alignment_yy_centered(y=y_train_rot_full, K1=K_mah(X1=X_train_rot_full, X2=X_train_rot_full, M=model_rfm_rot_base.M_rfm, gamma=model_rfm_rot_base.gamma, var=1.0)))
        list_align_centered_yy_rfm_rot_ARD.append(kernel_alignment_yy_centered(y=y_train_rot_full, K1=K_mah(X1=X_train_rot_full, X2=X_train_rot_full, M=model_rfm_rot_ARD.M_rfm, gamma=model_rfm_rot_ARD.gamma, var=1.0)))
        list_align_centered_yy_rfm_rot.append(kernel_alignment_yy_centered(y=y_train_rot_full, K1=K_mah(X1=X_train_rot_full, X2=X_train_rot_full, M=model_rfm_rot.M_rfm, gamma=model_rfm_rot.gamma, var=1.0)))
        list_align_centered_yy_rfm_align_base.append(kernel_alignment_yy_centered(y=y_train_align_full, K1=K_mah(X1=X_train_align_full, X2=X_train_align_full, M=model_rfm_align_base.M_rfm, gamma=model_rfm_align_base.gamma, var=1.0)))
        list_align_centered_yy_rfm_align_ARD.append(kernel_alignment_yy_centered(y=y_train_align_full, K1=K_mah(X1=X_train_align_full, X2=X_train_align_full, M=model_rfm_align_ARD.M_rfm, gamma=model_rfm_align_ARD.gamma, var=1.0)))
        list_align_centered_yy_rfm_align.append(kernel_alignment_yy_centered(y=y_train_align_full, K1=K_mah(X1=X_train_align_full, X2=X_train_align_full, M=model_rfm_align.M_rfm, gamma=model_rfm_align.gamma, var=1.0)))

        # save the M in 2x3 plots (rot: full, diag: RFM base, RFM, GP diag, GP full; align: full, diag: RFM base, RFM, GP diag, GP full)

        model_gp_rot_full, likelihood_rot_full, K_gp_rot_full, _, M_gp_rot_full, gamma_gp_rot_full  = train_gp(
            T=T_gp, X_train=torch.tensor(X_train_rot, dtype=torch.float64), y_train=torch.tensor(y_train_rot, dtype=torch.float64), X_test=None, y_test=None, full_metric=True,K_true=None
        )
        model_gp_align_full, likelihood_align_full, K_gp_align_full, _, M_gp_align_full, gamma_gp_align_full  = train_gp(
            T=T_gp, X_train=torch.tensor(X_train_align, dtype=torch.float64), y_train=torch.tensor(y_train_align, dtype=torch.float64), X_test=None, y_test=None, full_metric=True,K_true=None
        )
        model_gp_rot, likelihood_rot, K_gp_rot, _, M_gp_rot, gamma_gp_rot  = train_gp(
            T=T_gp, X_train=torch.tensor(X_train_rot, dtype=torch.float64), y_train=torch.tensor(y_train_rot, dtype=torch.float64), X_test=None, y_test=None, full_metric=False,K_true=None
        )
        model_gp_align, likelihood_align, K_gp_align, _, M_gp_align, gamma_gp_align  = train_gp(
            T=T_gp, X_train=torch.tensor(X_train_align, dtype=torch.float64), y_train=torch.tensor(y_train_align, dtype=torch.float64), X_test=None, y_test=None, full_metric=False,K_true=None
        )

        # make predictions
        model_gp_rot_full.eval(); likelihood_rot_full.eval(); model_gp_align_full.eval(); likelihood_align_full.eval(); model_gp_rot.eval(); likelihood_rot.eval(); model_gp_align.eval(); likelihood_align.eval()
        with torch.no_grad(), gpytorch.settings.fast_pred_var(), torch.inference_mode():
            y_pred_rot_full = likelihood_rot_full(model_gp_rot_full(torch.tensor(X_test_rot, dtype=torch.float64)))
            y_pred_align_full = likelihood_align_full(model_gp_align_full(torch.tensor(X_test_align, dtype=torch.float64)))
            y_pred_rot = likelihood_rot(model_gp_rot(torch.tensor(X_test_rot, dtype=torch.float64)))
            y_pred_align = likelihood_align(model_gp_align(torch.tensor(X_test_align, dtype=torch.float64)))

        # compute RMSE
        list_rmse_gp_rot_full.append(torch.sqrt(torch.mean((y_pred_rot_full.mean - torch.tensor(y_test_rot.flatten(), dtype=torch.float64))**2)).item())
        list_rmse_gp_align_full.append(torch.sqrt(torch.mean((y_pred_align_full.mean - torch.tensor(y_test_align.flatten(), dtype=torch.float64))**2)).item())
        list_rmse_gp_rot.append(torch.sqrt(torch.mean((y_pred_rot.mean - torch.tensor(y_test_rot.flatten(), dtype=torch.float64))**2)).item())
        list_rmse_gp_align.append(torch.sqrt(torch.mean((y_pred_align.mean - torch.tensor(y_test_align.flatten(), dtype=torch.float64))**2)).item())

        # compute alignments
        list_align_centered_gp_rot_full.append(kernel_alignment_centered(K1=K_true_rot, K2=K_mah(X1=X_train_rot_full, X2=X_train_rot_full, M=M_gp_rot_full, gamma=gamma_gp_rot_full, var=1.0)))
        list_align_centered_gp_align_full.append(kernel_alignment_centered(K1=K_true_align, K2=K_mah(X1=X_train_align_full, X2=X_train_align_full, M=M_gp_align_full, gamma=gamma_gp_align_full, var=1.0)))
        list_align_centered_gp_rot.append(kernel_alignment_centered(K1=K_true_rot, K2=K_mah(X1=X_train_rot_full, X2=X_train_rot_full, M=M_gp_rot, gamma=gamma_gp_rot, var=1.0)))
        list_align_centered_gp_align.append(kernel_alignment_centered(K1=K_true_align, K2=K_mah(X1=X_train_align_full, X2=X_train_align_full, M=M_gp_align, gamma=gamma_gp_align, var=1.0)))

        list_align_gp_rot_full.append(kernel_alignment(K1=K_true_rot, K2=K_mah(X1=X_train_rot_full, X2=X_train_rot_full, M=M_gp_rot_full, gamma=gamma_gp_rot_full, var=1.0)))
        list_align_gp_align_full.append(kernel_alignment(K1=K_true_align, K2=K_mah(X1=X_train_align_full, X2=X_train_align_full, M=M_gp_align_full, gamma=gamma_gp_align_full, var=1.0)))
        list_align_gp_rot.append(kernel_alignment(K1=K_true_rot, K2=K_mah(X1=X_train_rot_full, X2=X_train_rot_full, M=M_gp_rot, gamma=gamma_gp_rot, var=1.0)))
        list_align_gp_align.append(kernel_alignment(K1=K_true_align, K2=K_mah(X1=X_train_align_full, X2=X_train_align_full, M=M_gp_align, gamma=gamma_gp_align, var=1.0)))

        list_align_yy_gp_rot_full.append(kernel_alignment_yy(y=y_train_rot_full, K1=K_mah(X1=X_train_rot_full, X2=X_train_rot_full, M=M_gp_rot_full, gamma=gamma_gp_rot_full, var=1.0)))
        list_align_yy_gp_align_full.append(kernel_alignment_yy(y=y_train_align_full, K1=K_mah(X1=X_train_align_full, X2=X_train_align_full, M=M_gp_align_full, gamma=gamma_gp_align_full, var=1.0)))
        list_align_yy_gp_rot.append(kernel_alignment_yy(y=y_train_rot_full, K1=K_mah(X1=X_train_rot_full, X2=X_train_rot_full, M=M_gp_rot, gamma=gamma_gp_rot, var=1.0)))
        list_align_yy_gp_align.append(kernel_alignment_yy(y=y_train_align_full, K1=K_mah(X1=X_train_align_full, X2=X_train_align_full, M=M_gp_align, gamma=gamma_gp_align, var=1.0)))
       
        list_align_centered_yy_gp_rot_full.append(kernel_alignment_yy_centered(y=y_train_rot_full, K1=K_mah(X1=X_train_rot_full, X2=X_train_rot_full, M=M_gp_rot_full, gamma=gamma_gp_rot_full, var=1.0)))
        list_align_centered_yy_gp_align_full.append(kernel_alignment_yy_centered(y=y_train_align_full, K1=K_mah(X1=X_train_align_full, X2=X_train_align_full, M=M_gp_align_full, gamma=gamma_gp_align_full, var=1.0)))
        list_align_centered_yy_gp_rot.append(kernel_alignment_yy_centered(y=y_train_rot_full, K1=K_mah(X1=X_train_rot_full, X2=X_train_rot_full, M=M_gp_rot, gamma=gamma_gp_rot, var=1.0)))
        list_align_centered_yy_gp_align.append(kernel_alignment_yy_centered(y=y_train_align_full, K1=K_mah(X1=X_train_align_full, X2=X_train_align_full, M=M_gp_align, gamma=gamma_gp_align, var=1.0)))

        
        titles_rot = [
            "Rotated - GP Diagonal Metric",
            "Rotated - GP Full Metric",
            "Rotated - RFM Baseline",
            "Rotated - RFM",
            "Rotated - RFM ARD",
            "Rotated - True M",
        ]
        titles_align = [
            "Aligned - GP Diagonal Metric",
            "Aligned - GP Full Metric",
            "Aligned - RFM Baseline",
            "Aligned - RFM",
            "Aligned - RFM ARD",
            "Aligned - True M",
        ]

        mats_rot = [
            M_gp_rot,
            M_gp_rot_full,
            model_rfm_rot_base.M_rfm,
            model_rfm_rot.M_rfm,
            model_rfm_rot_ARD.M_rfm,
            M_true_rot,
        ]
        mats_align = [
            M_gp_align,
            M_gp_align_full,
            model_rfm_align_base.M_rfm,
            model_rfm_align.M_rfm,
            model_rfm_align_ARD.M_rfm,
            M_true_align,
        ]

        fig, axes = plt.subplots(2, 3, figsize=(18, 12), constrained_layout=True)
        axes = axes.ravel()

        im_last = None
        for ax, M, title in zip(axes, mats_rot, titles_rot):
            # im = ax.imshow(M, cmap="bwr", norm=norm, interpolation="nearest", aspect="equal")
            all_vals = M.ravel()
            v = np.nanpercentile(np.abs(all_vals), 100)  
            norm = TwoSlopeNorm(vmin=-v, vcenter=0.0, vmax=v)
            im = ax.imshow(M, cmap="bwr", norm=norm, interpolation="nearest", aspect="equal")
            ax.set_title(title, fontsize=14, fontweight='bold')
            # visualize x and y axes, with the dimensions of M
            ax.xaxis.set_major_locator(MultipleLocator(1))
            ax.yaxis.set_major_locator(MultipleLocator(1))
            ax.set_xlabel("Dimension", fontsize=14)
            ax.set_ylabel("Dimension", fontsize=14)
            # fig.colorbar(im, ax=ax)
            cbar = fig.colorbar(im, ax=ax)
            cbar.ax.tick_params(labelsize=14)
            im_last = im

        plt.suptitle(f"Synthetic Data (M true rot) - n={n}", fontsize=20, fontweight='bold', y=1.02)

        plt.savefig(f"src/Fig/curse_of_dimensionality/d_{dim}/synth_data/rot_n{n}.png", dpi=300, bbox_inches="tight")
        plt.close()


        fig, axes = plt.subplots(2, 3, figsize=(18, 12), constrained_layout=True)
        axes = axes.ravel()
        for ax, M, title in zip(axes, mats_align, titles_align):
            all_vals = M.ravel()
            v = np.nanpercentile(np.abs(all_vals), 100)
            norm = TwoSlopeNorm(vmin=-v, vcenter=0.0, vmax=v)
            im = ax.imshow(M, cmap="bwr", norm=norm, interpolation="nearest", aspect="equal")
            ax.set_title(title, fontsize=14, fontweight='bold') 
            # visualize x and y axes, with the dimensions of M
            ax.xaxis.set_major_locator(MultipleLocator(1))
            ax.yaxis.set_major_locator(MultipleLocator(1))
            ax.set_xlabel("Dimension", fontsize=14)
            ax.set_ylabel("Dimension", fontsize=14)
            cbar = fig.colorbar(im, ax=ax)
            cbar.ax.tick_params(labelsize=14)
            im_last = im

        plt.suptitle(f"Synthetic Data (M true align) - n={n}", fontsize=20, fontweight='bold', y=1.02)
        plt.savefig(f"src/Fig/curse_of_dimensionality/d_{dim}/synth_data/align_n{n}.png", dpi=300, bbox_inches="tight")
        plt.close()

    # save the alignment data into a numpy array
    np.save(f"src/Fig/curse_of_dimensionality/d_{dim}/alignment/data_synth_rot.npy", np.array([list_align_rfm_rot_base, list_align_rfm_rot, list_align_rfm_rot_ARD, list_align_gp_rot, list_align_gp_rot_full]))
    np.save(f"src/Fig/curse_of_dimensionality/d_{dim}/alignment/data_synth_align.npy", np.array([list_align_rfm_align_base, list_align_rfm_align, list_align_rfm_align_ARD, list_align_gp_align, list_align_gp_align_full]))
    np.save(f"src/Fig/curse_of_dimensionality/d_{dim}/alignment/data_synth_rot_centered.npy", np.array([list_align_centered_rfm_rot_base, list_align_centered_rfm_rot, list_align_centered_rfm_rot_ARD, list_align_centered_gp_rot, list_align_centered_gp_rot_full]))
    np.save(f"src/Fig/curse_of_dimensionality/d_{dim}/alignment/data_synth_align_centered.npy", np.array([list_align_centered_rfm_align_base, list_align_centered_rfm_align, list_align_centered_rfm_align_ARD, list_align_centered_gp_align, list_align_centered_gp_align_full]))
    np.save(f"src/Fig/curse_of_dimensionality/d_{dim}/alignment/data_synth_rot_yy.npy", np.array([list_align_yy_rfm_rot_base, list_align_yy_rfm_rot, list_align_yy_rfm_rot_ARD, list_align_yy_gp_rot, list_align_yy_gp_rot_full]))
    np.save(f"src/Fig/curse_of_dimensionality/d_{dim}/alignment/data_synth_align_yy.npy", np.array([list_align_yy_rfm_align_base, list_align_yy_rfm_align, list_align_yy_rfm_align_ARD, list_align_yy_gp_align, list_align_yy_gp_align_full]))
    np.save(f"src/Fig/curse_of_dimensionality/d_{dim}/alignment/data_synth_rot_centered_yy.npy", np.array([list_align_centered_yy_rfm_rot_base, list_align_centered_yy_rfm_rot, list_align_centered_yy_rfm_rot_ARD, list_align_centered_yy_gp_rot, list_align_centered_yy_gp_rot_full]))
    np.save(f"src/Fig/curse_of_dimensionality/d_{dim}/alignment/data_synth_align_centered_yy.npy", np.array([list_align_centered_yy_rfm_align_base, list_align_centered_yy_rfm_align, list_align_centered_yy_rfm_align_ARD, list_align_centered_yy_gp_align, list_align_centered_yy_gp_align_full]))

    # save the data into a numpy array
    np.save(f"src/Fig/curse_of_dimensionality/d_{dim}/RMSE/data_synth_rot.npy", np.array([list_rmse_rfm_rot_base, list_rmse_rfm_rot, list_rmse_rfm_rot_ARD, list_rmse_gp_rot, list_rmse_gp_rot_full]))
    np.save(f"src/Fig/curse_of_dimensionality/d_{dim}/RMSE/data_synth_align.npy", np.array([list_rmse_rfm_align_base, list_rmse_rfm_align, list_rmse_rfm_align_ARD, list_rmse_gp_align, list_rmse_gp_align_full]))


    # plot the RMSE over n
    plt.figure(figsize=(18, 8))
    plt.subplot(1, 2, 1)
    plt.plot(list_n, list_rmse_rfm_rot_base, label="RFM Baseline", marker='o', color='orange')
    plt.plot(list_n, list_rmse_rfm_rot, label="RFM", marker='o', color='blue')
    plt.plot(list_n, list_rmse_rfm_rot_ARD, label="RFM ARD", marker='o', color='slategray')
    plt.plot(list_n, list_rmse_gp_rot, label="GP Diag", marker='x', color='green')
    plt.plot(list_n, list_rmse_gp_rot_full, label="GP Full", marker='x', color='red')
    plt.xlabel("Number of training points (n)", fontsize=14, fontweight='bold')
    plt.ylabel("RMSE", fontsize=14, fontweight='bold')
    # plt.yscale("log")
    plt.grid()
    # plt.ylim(bottom=1e-1, top=2*1e1)
    plt.legend()
    plt.title("Rotated Data", fontsize=16, fontweight='bold')
    plt.subplot(1, 2, 2)
    plt.plot(list_n, list_rmse_rfm_align_base, label="RFM Baseline", marker='o', color='orange')
    plt.plot(list_n, list_rmse_rfm_align, label="RFM", marker='o', color='blue')
    plt.plot(list_n, list_rmse_rfm_align_ARD, label="RFM ARD", marker='o', color='slategray')
    plt.plot(list_n, list_rmse_gp_align, label="GP Diag", marker='x', color='green')
    plt.plot(list_n, list_rmse_gp_align_full, label="GP Full", marker='x', color='red')
    plt.xlabel("Number of training points (n)", fontsize=14, fontweight='bold')
    plt.ylabel("RMSE", fontsize=14, fontweight='bold')
    # plt.yscale("log")
    # plt.ylim(bottom=1e-1, top=2*1e1)
    plt.legend()
    plt.title("Aligned Data", fontsize=16, fontweight='bold')
    plt.grid()
    plt.tight_layout()
    plt.suptitle(f"RMSE vs n -- d={dim}", fontsize=20, fontweight='bold')
    plt.subplots_adjust(top=0.9)
    plt.savefig(f"src/Fig/curse_of_dimensionality/d_{dim}/RMSE/RMSE_vs_n_synth_data.png")
    plt.close()

    # plot the kernel alignment over n
    plt.figure(figsize=(18, 8))
    plt.subplot(1, 2, 1)
    plt.plot(list_n, list_align_rfm_rot_base, label="RFM Baseline", marker='o', color='orange')
    plt.plot(list_n, list_align_rfm_rot, label="RFM", marker='o', color='blue')
    plt.plot(list_n, list_align_rfm_rot_ARD, label="RFM ARD", marker='o', color='slategray')
    plt.plot(list_n, list_align_gp_rot, label="GP Diag", marker='x', color='green')
    plt.plot(list_n, list_align_gp_rot_full, label="GP Full", marker='x', color='red')
    plt.xlabel("Number of training points (n)", fontsize=14, fontweight='bold')
    plt.ylabel("Kernel Alignment", fontsize=14, fontweight='bold')
    plt.grid()
    # plt.ylim(bottom=0.5, top=1.02)
    plt.legend()
    plt.title("Rotated Data", fontsize=16, fontweight='bold')
    plt.subplot(1, 2, 2)
    plt.plot(list_n, list_align_rfm_align_base, label="RFM Baseline", marker='o', color='orange')
    plt.plot(list_n, list_align_rfm_align, label="RFM", marker='o', color='blue')
    plt.plot(list_n, list_align_rfm_align_ARD, label="RFM ARD", marker='o', color='slategray')
    plt.plot(list_n, list_align_gp_align, label="GP Diag", marker='x', color='green')
    plt.plot(list_n, list_align_gp_align_full, label="GP Full", marker='x', color='red')
    plt.xlabel("Number of training points (n)", fontsize=14, fontweight='bold')
    plt.ylabel("Kernel Alignment", fontsize=14, fontweight='bold')
    # plt.ylim(bottom=0.5, top=1.02)
    plt.grid()
    plt.legend()
    plt.title("Aligned Data", fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.suptitle(f"Kernel Alignment vs n -- d={dim}", fontsize=20, fontweight='bold')
    plt.subplots_adjust(top=0.9)
    plt.savefig(f"src/Fig/curse_of_dimensionality/d_{dim}/alignment/Alignment_vs_n_synth_data.png")
    plt.close()

    # plot the kernel alignment over n
    plt.figure(figsize=(18, 8))
    plt.subplot(1, 2, 1)
    plt.plot(list_n, list_align_centered_rfm_rot_base, label="RFM Baseline", marker='o', color='orange')
    plt.plot(list_n, list_align_centered_rfm_rot, label="RFM", marker='o', color='blue')
    plt.plot(list_n, list_align_centered_rfm_rot_ARD, label="RFM ARD", marker='o', color='slategray')
    plt.plot(list_n, list_align_centered_gp_rot, label="GP Diag", marker='x', color='green')
    plt.plot(list_n, list_align_centered_gp_rot_full, label="GP Full", marker='x', color='red')
    plt.xlabel("Number of training points (n)", fontsize=14, fontweight='bold')
    plt.ylabel("Kernel Centered Alignment", fontsize=14, fontweight='bold')
    plt.grid()
    # plt.ylim(bottom=0.5, top=1.02)
    plt.legend()
    plt.title("Rotated Data", fontsize=16, fontweight='bold')
    plt.subplot(1, 2, 2)
    plt.plot(list_n, list_align_centered_rfm_align_base, label="RFM Baseline", marker='o', color='orange')
    plt.plot(list_n, list_align_centered_rfm_align, label="RFM", marker='o', color='blue')
    plt.plot(list_n, list_align_centered_rfm_align_ARD, label="RFM ARD", marker='o', color='slategray')
    plt.plot(list_n, list_align_centered_gp_align, label="GP Diag", marker='x', color='green')
    plt.plot(list_n, list_align_centered_gp_align_full, label="GP Full", marker='x', color='red')
    plt.xlabel("Number of training points (n)", fontsize=14, fontweight='bold')
    plt.ylabel("Kernel Centered Alignment", fontsize=14, fontweight='bold')
    # plt.ylim(bottom=0.5, top=1.02)
    plt.grid()
    plt.legend()
    plt.title("Aligned Data", fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.suptitle(f"Centered Kernel Alignment vs n -- d={dim}", fontsize=20, fontweight='bold')
    plt.subplots_adjust(top=0.9)
    plt.savefig(f"src/Fig/curse_of_dimensionality/d_{dim}/alignment/Centered_alignment_vs_n_synth_data.png")
    plt.close()

    # plot the kernel alignment over n (yy)
    plt.figure(figsize=(18, 8))
    plt.subplot(1, 2, 1)
    plt.plot(list_n, list_align_yy_rfm_rot_base, label="RFM Baseline", marker='o', color='orange')
    plt.plot(list_n, list_align_yy_rfm_rot, label="RFM", marker='o', color='blue')
    plt.plot(list_n, list_align_yy_rfm_rot_ARD, label="RFM ARD", marker='o', color='slategray')
    plt.plot(list_n, list_align_yy_gp_rot, label="GP Diag", marker='x', color='green')
    plt.plot(list_n, list_align_yy_gp_rot_full, label="GP Full", marker='x', color='red')
    plt.xlabel("Number of training points (n)", fontsize=14, fontweight='bold')
    plt.ylabel("Kernel Alignment yy", fontsize=14, fontweight='bold')
    plt.grid()
    # plt.ylim(bottom=0.5, top=1.02)
    plt.legend()
    plt.title("Rotated Data", fontsize=16, fontweight='bold')
    plt.subplot(1, 2, 2)
    plt.plot(list_n, list_align_yy_rfm_align_base, label="RFM Baseline", marker='o', color='orange')
    plt.plot(list_n, list_align_yy_rfm_align, label="RFM", marker='o', color='blue')
    plt.plot(list_n, list_align_yy_rfm_align_ARD, label="RFM ARD", marker='o', color='slategray')
    plt.plot(list_n, list_align_yy_gp_align, label="GP Diag", marker='x', color='green')
    plt.plot(list_n, list_align_yy_gp_align_full, label="GP Full", marker='x', color='red')
    plt.xlabel("Number of training points (n)", fontsize=14, fontweight='bold')
    plt.ylabel("Kernel Alignment yy", fontsize=14, fontweight='bold')
    # plt.ylim(bottom=0.5, top=1.02)
    plt.grid()
    plt.legend()
    plt.title("Aligned Data", fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.suptitle(f"Kernel Alignment yy vs n -- d={dim}", fontsize=20, fontweight='bold')
    plt.subplots_adjust(top=0.9)
    plt.savefig(f"src/Fig/curse_of_dimensionality/d_{dim}/alignment/Alignment_yy_vs_n_synth_data.png")
    plt.close()

    # plot the kernel alignment over n (centered yy)
    plt.figure(figsize=(18, 8))
    plt.subplot(1, 2, 1)
    plt.plot(list_n, list_align_centered_yy_rfm_rot_base, label="RFM Baseline", marker='o', color='orange')
    plt.plot(list_n, list_align_centered_yy_rfm_rot, label="RFM", marker='o', color='blue')
    plt.plot(list_n, list_align_centered_yy_rfm_rot_ARD, label="RFM ARD", marker='o', color='slategray')
    plt.plot(list_n, list_align_centered_yy_gp_rot, label="GP Diag", marker='x', color='green')
    plt.plot(list_n, list_align_centered_yy_gp_rot_full, label="GP Full", marker='x', color='red')
    plt.xlabel("Number of training points (n)", fontsize=14, fontweight='bold')
    plt.ylabel("Centered Kernel Alignment yy", fontsize=14, fontweight='bold')      
    plt.grid()
    # plt.ylim(bottom=0.5, top=1.02)
    plt.legend()
    plt.title("Rotated Data", fontsize=16, fontweight='bold')
    plt.subplot(1, 2, 2)
    plt.plot(list_n, list_align_centered_yy_rfm_align_base, label="RFM Baseline", marker='o', color='orange')
    plt.plot(list_n, list_align_centered_yy_rfm_align, label="RFM", marker='o', color='blue')
    plt.plot(list_n, list_align_centered_yy_rfm_align_ARD, label="RFM ARD", marker='o', color='slategray')
    plt.plot(list_n, list_align_centered_yy_gp_align, label="GP Diag", marker='x', color='green')
    plt.plot(list_n, list_align_centered_yy_gp_align_full, label="GP Full", marker='x', color='red')
    plt.xlabel("Number of training points (n)", fontsize=14, fontweight='bold')
    plt.ylabel("Centered Kernel Alignment yy", fontsize=14, fontweight='bold')  
    # plt.ylim(bottom=0.5, top=1.02)
    plt.grid()
    plt.legend()
    plt.title("Aligned Data", fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.suptitle(f"Centered Kernel Alignment yy vs n -- d={dim}", fontsize=20, fontweight='bold')
    plt.subplots_adjust(top=0.9)
    plt.savefig(f"src/Fig/curse_of_dimensionality/d_{dim}/alignment/Centered_Alignment_yy_vs_n_synth_data.png")
    plt.close()

    
def f_cubic(X):
    # this function is, f(x) = 5 * x1^3 + 2 * x11^2 + 10 * x21
    if X.shape[1] < 3:
        # raise ValueError("d must be at least 3")
        # just use a dimension, use just x2
        return (5 * X[:, 1])[:, None]
    
    elif X.shape[1] < 11:
        # just use two dimensions, use x1 and x2
        return (5 * X[:, 0]**3 + 2 * X[:, 1]**2)[:, None]
    
    elif X.shape[1] < 21:
        # just use three dimensions, use x1, x2 and x3
        return (5 * X[:, 0]**3 + 2 * X[:, 1]**2 + 10 * X[:, 14])[:, None]
    
    return (5 * X[:, 0]**3 + 2 * X[:, 10]**2 + 10 * X[:, 20])[:, None]   

def fstar(X):
    # this function is, f(x) = x1 * x10 * 1_{x50 > 0}
    if X.shape[1] < 15:
        # just use a dimension, use just x2
        return (X[:, 1] * (X[:, 1] > 0))[:,None]
    return (X[:, 0] * X[:, 9] * (X[:, 14] > 0))[:,None] 

def randmat(X):
    np.random.seed(0)
    if X.shape[1] < 2:
        # just use the first dimension
        true_K = np.random.randn(1, 1)
        return (X[:, :1] @ true_K).reshape(-1, 1)
    elif X.shape[1] < 5:
        # just use the first two dimensions
        true_K = np.random.randn(2, 1)
        return (X[:, :2] @ true_K).reshape(-1, 1)
    elif X.shape[1] < 20:
        # just use the first five dimensions
        true_K = np.random.randn(5, 1)
        return (X[:, :5] @ true_K).reshape(-1, 1)
    else:
        true_K = np.random.randn(20, 1)
        return (X[:, :20] @ true_K).reshape(-1, 1)

def gen_over_n(list_n, desc, test_n=750, T=10, T_gp=1000, norm_control=False, dim=100):
    """
    Run experiments over different training sizes and save diagnostics.

    For each description in `desc` ("cubic", "fstar", "randmat") and each n in
    `list_n` this function:
    - (re)uses a pool of inputs of size max(list_n) and evaluates the chosen target,
    - fits RFM variants (baseline, ARD) and GP variants (diag/full),
    - computes RMSE on a held-out test set and several kernel-alignment metrics,
    - saves learned metric visualizations and .npy summary arrays under
        src/Fig/curse_of_dimensionality/d_{dim}/.

    Parameters
    ----------
    list_n : sequence[int]
        Training sizes to evaluate (uses prefixes of a pool of size max(list_n)).
    desc : sequence[str]
        Which target problems to run. Supported: "cubic", "fstar", "randmat".
    test_n : int, default=750
        Number of test points.
    T : int, default=10
        RFM hyperparameter (passed to RFM constructor).
    T_gp : int, default=1000
        GP training iterations (passed to train_gp).
    norm_control : bool, default=False
        Passed to RFM constructors.
    dim : int, default=100
        Input dimensionality and metric matrix size.

    Notes
    -----
    Seeds numpy and torch for reproducibility, creates output directories,
    may be slow due to multiple model trainings, and writes results to disk.
    """
    

    # set the seed
    np.random.seed(0)
    torch.manual_seed(0)

    os.makedirs(f"src/Fig/curse_of_dimensionality/d_{dim}/synth_data", exist_ok=True)
    os.makedirs(f"src/Fig/curse_of_dimensionality/d_{dim}/RMSE", exist_ok=True)
    os.makedirs(f"src/Fig/curse_of_dimensionality/d_{dim}/alignment", exist_ok=True)
    os.makedirs(f"src/Fig/curse_of_dimensionality/d_{dim}/cubic", exist_ok=True)
    os.makedirs(f"src/Fig/curse_of_dimensionality/d_{dim}/randmat", exist_ok=True)
    os.makedirs(f"src/Fig/curse_of_dimensionality/d_{dim}/fstar", exist_ok=True)

    os.makedirs(f"src/Fig/curse_of_dimensionality/d_{dim}/alignment", exist_ok=True)
    os.makedirs(f"src/Fig/curse_of_dimensionality/d_{dim}/RMSE", exist_ok=True)


    for des in desc:
        print(f"Description: {des}")
        list_rmse_rfm = []
        list_rmse_rfm_ARD = []
        list_rmse_rfm_base = []
        list_rmse_gp = []
        list_rmse_gp_full = []

        list_align_yy_rfm = []
        list_align_yy_rfm_ARD = []
        list_align_yy_rfm_base = []
        list_align_yy_gp = []
        list_align_yy_gp_full = []

        list_align_centered_yy_rfm = []
        list_align_centered_yy_rfm_ARD = []
        list_align_centered_yy_rfm_base = []
        list_align_centered_yy_gp = []
        list_align_centered_yy_gp_full = []


        # create the train and test data outside the loop with the highest n, then just select the first n points for each n in list_n
        X_train_full = np.random.uniform(-1, 1, size=(int(max(list_n)), dim))
        X_test = np.random.uniform(-1, 1, size=(test_n, dim))
        if des == "cubic":
            func = f_cubic
        elif des == "fstar":
            func = fstar 
        elif des == "randmat":
            func = randmat

        y_test = func(X_test)

        for n in list_n:
            print(f"Number of training points: {n}")
            X_train = X_train_full[:n, :]
            y_train = func(X_train) 
            y_train_full = func(X_train_full)
            

            model_rfm_base = RFM(
                X_train=X_train, y_train=y_train.flatten(), T = T, gamma=1.0, eps=1e-3, lam=1e-3, K_true=None, norm_control=norm_control, baseline=True, ARD=False
            )
            model_rfm = RFM(
                X_train=X_train, y_train=y_train.flatten(), T = T, gamma=1.0, eps=1e-3, lam=1e-3, K_true=None, norm_control=norm_control, baseline=False, ARD=False
            )
            model_rfm_ARD = RFM(
                X_train=X_train, y_train=y_train.flatten(), T = T, gamma=1.0, eps=1e-3, lam=1e-3, K_true=None, norm_control=norm_control, baseline=False, ARD=True
            )

            model_rfm_base.fit()
            model_rfm.fit()
            model_rfm_ARD.fit()

            list_rmse_rfm_base.append(model_rfm_base.rmse(X_test, y_test.flatten()))
            list_rmse_rfm.append(model_rfm.rmse(X_test, y_test.flatten()))
            list_rmse_rfm_ARD.append(model_rfm_ARD.rmse(X_test, y_test.flatten()))

            model_gp_full, likelihood_full, K_gp_full, _, M_gp_full, gamma_gp_full = train_gp(
                T=T_gp, X_train=torch.tensor(X_train, dtype=torch.float64), y_train=torch.tensor(y_train, dtype=torch.float64), X_test=None, y_test=None, full_metric=True,K_true=None
            )
            model_gp, likelihood_gp, K_gp, _, M_gp, gamma_gp = train_gp(
                T=T_gp, X_train=torch.tensor(X_train, dtype=torch.float64), y_train=torch.tensor(y_train, dtype=torch.float64), X_test=None, y_test=None, full_metric=False,K_true=None
            )

            model_gp_full.eval(); likelihood_full.eval(); model_gp.eval(); likelihood_gp.eval()
            with torch.no_grad(), gpytorch.settings.fast_pred_var():
                y_pred_full = likelihood_full(model_gp_full(torch.tensor(X_test, dtype=torch.float64)))
                y_pred = likelihood_gp(model_gp(torch.tensor(X_test, dtype=torch.float64)))

            list_rmse_gp_full.append(torch.sqrt(torch.mean((y_pred_full.mean - torch.tensor(y_test.flatten(), dtype=torch.float64))**2)).item())
            list_rmse_gp.append(torch.sqrt(torch.mean((y_pred.mean - torch.tensor(y_test.flatten(), dtype=torch.float64))**2)).item())

            list_align_yy_rfm_base.append(kernel_alignment_yy(y=y_train_full.flatten(), K1=K_mah(X1=X_train_full, X2=X_train_full, M=model_rfm_base.M_rfm, gamma=model_rfm_base.gamma, var=1.0)))
            list_align_yy_rfm.append(kernel_alignment_yy(y=y_train_full.flatten(), K1=K_mah(X1=X_train_full, X2=X_train_full, M=model_rfm.M_rfm, gamma=model_rfm.gamma, var=1.0)))
            list_align_yy_rfm_ARD.append(kernel_alignment_yy(y=y_train_full.flatten(), K1=K_mah(X1=X_train_full, X2=X_train_full, M=model_rfm_ARD.M_rfm, gamma=model_rfm_ARD.gamma, var=1.0)))
            list_align_yy_gp_full.append(kernel_alignment_yy(y=y_train_full.flatten(), K1=K_mah(X1=X_train_full, X2=X_train_full, M=M_gp_full, gamma=gamma_gp_full, var=1.0)))
            list_align_yy_gp.append(kernel_alignment_yy(y=y_train_full.flatten(), K1=K_mah(X1=X_train_full, X2=X_train_full, M=M_gp, gamma=gamma_gp, var=1.0)))

            list_align_centered_yy_rfm_base.append(kernel_alignment_yy_centered(y=y_train_full.flatten(), K1=K_mah(X1=X_train_full, X2=X_train_full, M=model_rfm_base.M_rfm, gamma=model_rfm_base.gamma, var=1.0)))
            list_align_centered_yy_rfm.append(kernel_alignment_yy_centered(y=y_train_full.flatten(), K1=K_mah(X1=X_train_full, X2=X_train_full, M=model_rfm.M_rfm, gamma=model_rfm.gamma, var=1.0)))
            list_align_centered_yy_rfm_ARD.append(kernel_alignment_yy_centered(y=y_train_full.flatten(), K1=K_mah(X1=X_train_full, X2=X_train_full, M=model_rfm_ARD.M_rfm, gamma=model_rfm_ARD.gamma, var=1.0)))
            list_align_centered_yy_gp_full.append(kernel_alignment_yy_centered(y=y_train_full.flatten(), K1=K_mah(X1=X_train_full, X2=X_train_full, M=M_gp_full, gamma=gamma_gp_full, var=1.0)))
            list_align_centered_yy_gp.append(kernel_alignment_yy_centered(y=y_train_full.flatten(), K1=K_mah(X1=X_train_full, X2=X_train_full, M=M_gp, gamma=gamma_gp, var=1.0)))

            titles = [
            "GP - Diag Metric",
            "GP - Full Metric",
            "RFM Baseline",
            "RFM ARD",
            "RFM"
        ]

            mats_ = [
                M_gp,
                M_gp_full,
                model_rfm_base.M_rfm,
                model_rfm_ARD.M_rfm,
                model_rfm.M_rfm
            ]

 
            if des == "randmat" and dim >= 20:
                tit_plt = "Randmat K[0:20]"
            elif des == "randmat" and dim < 2:
                tit_plt = "Randmat K[0:1]"
            elif des == "randmat" and dim < 5:
                tit_plt = "Randmat K[0:2]"
            elif des == "randmat" and dim < 20:
                tit_plt = "Randmat K[0:5]"

            elif des == "fstar" and dim < 15:
                # tit_plt = "Fstar y = x1 * x10 * 1_{x15 > 0}"
                tit_plt = "Fstar y = x1 * 1_{x1 > 0}"
            elif des == "fstar" and dim >= 15:
                tit_plt = "Fstar y = x1 * x10 * 1_{x15 > 0}"
            elif des == "cubic" and dim < 3:
                # tit_plt = "Cubic y = 5*x1^3 + 2*x11^2 + 10*x21"
                tit_plt = "Cubic y = 5*x1"
            elif des == "cubic" and dim < 11:
                tit_plt = "Cubic y = 5*x1^3 + 2*x2^2"
            elif des == "cubic" and dim < 21:
                tit_plt = "Cubic y = 5*x1^3 + 2*x2^2 + 10*x15"
            elif des == "cubic" and dim >= 21:
                tit_plt = "Cubic y = 5*x1^3 + 2*x11^2 + 10*x21"

            fig, axes = plt.subplots(2, 3, figsize=(18, 12), constrained_layout=True)
            axes = axes.ravel()

            im_last = None
            for ax, M, title in zip(axes, mats_, titles):
                # im = ax.imshow(M, cmap="bwr", norm=norm, interpolation="nearest", aspect="equal")
                all_vals = M.ravel()
                v = np.nanpercentile(np.abs(all_vals), 100)  
                norm = TwoSlopeNorm(vmin=-v, vcenter=0.0, vmax=v)
                im = ax.imshow(M, cmap="bwr", norm=norm, interpolation="nearest", aspect="equal")
                ax.set_title(title, fontsize=14, fontweight='bold')
                # visualize x and y axes, with the dimensions of M
                ax.xaxis.set_major_locator(MultipleLocator(1))
                ax.yaxis.set_major_locator(MultipleLocator(1))
                ax.set_xlabel("Dimension", fontsize=14)
                ax.set_ylabel("Dimension", fontsize=14)
                # fig.colorbar(im, ax=ax)
                cbar = fig.colorbar(im, ax=ax)
                cbar.ax.tick_params(labelsize=14)
                im_last = im

            # not show the last empty subplot
            axes[-1].set_visible(False)

            fig.canvas.draw()  # importantissimo: forza il layout finale

            # take only the plotting axes (no separate colorbar axes)
            plot_axes = [ax for ax in axes if ax.get_visible()]

            # bounding box 
            bbox = mtransforms.Bbox.union([ax.get_position() for ax in plot_axes])
            cx = (bbox.x0 + bbox.x1) / 2.0

            # center the title on the grid of plots
            fig.suptitle(f"{tit_plt} -- n={n}", fontsize=20, fontweight='bold',
                        x=cx, y=1.02, ha='center')
            
            plt.savefig(f"src/Fig/curse_of_dimensionality/d_{dim}/{des}/n{n}.png", dpi=300, bbox_inches="tight")
            plt.close()


        # save the data into a numpy array
        np.save(f"src/Fig/curse_of_dimensionality/d_{dim}/RMSE/data_{des}.npy", np.array([list_rmse_rfm_base, list_rmse_rfm, list_rmse_rfm_ARD, list_rmse_gp, list_rmse_gp_full]))

        np.save(f"src/Fig/curse_of_dimensionality/d_{dim}/alignment/data_{des}.npy", np.array([list_align_yy_rfm_base, list_align_yy_rfm, list_align_yy_rfm_ARD, list_align_yy_gp, list_align_yy_gp_full]))
        np.save(f"src/Fig/curse_of_dimensionality/d_{dim}/alignment/data_{des}_centerd.npy", np.array([list_align_centered_yy_rfm_base, list_align_centered_yy_rfm, list_align_centered_yy_rfm_ARD, list_align_centered_yy_gp, list_align_centered_yy_gp_full]))

        # plot the RMSE over n
        plt.figure(figsize=(16, 8))
        plt.plot(list_n, list_rmse_rfm_base, label="RFM Baseline", marker='o', color='orange')
        plt.plot(list_n, list_rmse_rfm, label="RFM", marker='o', color='blue')
        plt.plot(list_n, list_rmse_rfm_ARD, label="RFM ARD", marker='o', color='slategray')
        plt.plot(list_n, list_rmse_gp, label="GP Diag", marker='x', color='green')
        plt.plot(list_n, list_rmse_gp_full, label="GP Full", marker='x', color='red')
        plt.xlabel("Number of training points (n)", fontsize=14, fontweight='bold')
        plt.ylabel("RMSE", fontsize=14, fontweight='bold')
        # plt.yscale("log")
        plt.grid()
        # plt.ylim(bottom=1e-1, top=2*1e1)
        plt.title(f"{des} data -- d={dim}", fontsize=16, fontweight='bold')
        plt.legend()
        plt.tight_layout()
        plt.savefig(f"src/Fig/curse_of_dimensionality/d_{dim}/RMSE/RMSE_vs_n_{des}_data.png")
        plt.close()

        plt.figure(figsize=(16, 8))
        plt.plot(list_n, list_align_yy_rfm_base, label="RFM Baseline", marker='o', color='orange')
        plt.plot(list_n, list_align_yy_rfm, label="RFM", marker='o', color='blue')
        plt.plot(list_n, list_align_yy_rfm_ARD, label="RFM ARD", marker='o', color='slategray')
        plt.plot(list_n, list_align_yy_gp, label="GP Diag", marker='x', color='green')
        plt.plot(list_n, list_align_yy_gp_full, label="GP Full", marker='x', color='red')
        plt.xlabel("Number of training points (n)", fontsize=14, fontweight='bold')
        plt.ylabel("Kernel Alignment yy", fontsize=14, fontweight='bold')
        plt.grid()
        # plt.ylim(bottom=0.5, top=1.02)
        plt.title(f"{des} data, Kernel Alignment yy -- d={dim}", fontsize=16, fontweight='bold')
        plt.legend()
        plt.tight_layout()
        plt.savefig(f"src/Fig/curse_of_dimensionality/d_{dim}/alignment/Alignment_yy_vs_n_{des}_data.png")
        plt.close() 

        plt.figure(figsize=(16, 8))
        plt.plot(list_n, list_align_centered_yy_rfm_base, label="RFM Baseline", marker='o', color='orange')
        plt.plot(list_n, list_align_centered_yy_rfm, label="RFM", marker='o', color='blue')
        plt.plot(list_n, list_align_centered_yy_rfm_ARD, label="RFM ARD", marker='o', color='slategray')
        plt.plot(list_n, list_align_centered_yy_gp, label="GP Diag", marker='x', color='green')
        plt.plot(list_n, list_align_centered_yy_gp_full, label="GP Full", marker='x', color='red')
        plt.xlabel("Number of training points (n)", fontsize=14, fontweight='bold')
        plt.ylabel("Centered Kernel Alignment yy", fontsize=14, fontweight='bold')
        plt.grid()
        # plt.ylim(bottom=0.5, top=1.02)
        plt.title(f"{des} data, Centered Kernel Alignment yy -- d={dim}", fontsize=16, fontweight='bold')
        plt.legend()    
        plt.tight_layout()
        plt.savefig(f"src/Fig/curse_of_dimensionality/d_{dim}/alignment/Centered_Alignment_yy_vs_n_{des}_data.png")
        plt.close()
