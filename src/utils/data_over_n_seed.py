import numpy as np
import torch
import os
import gpytorch
import random
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
from matplotlib.colors import TwoSlopeNorm
import matplotlib.transforms as mtransforms
from utils import create_synth_joint, K_mah, kernel_alignment, kernel_alignment_centered, RFM, train_gp

"""
Data Over N with Seed Variation Module
========================================

This module evaluates RFM and GP metric-learning methods across varying training
set sizes (n) and multiple random seeds to assess robustness and scalability.

Key Functions
-------------

train_and_plot_synthetic_ARD_seed(list_n, ...)
    Train RFM (ARD) and GP on synthetic data from a Gaussian process with rotated
    and aligned metric matrices across multiple seeds. Computes RMSE and kernel
    alignment, aggregates results with mean/std across seeds.

train_and_plot_gen_ARD_seed(list_n, desc, ...)
    Train RFM (ARD) and GP on generative tasks (cubic, fstar) across multiple
    seeds. Evaluates RMSE and saves metric visualizations.

train_and_plot_synthetic_seed(list_n, ...)
    Train RFM (non-ARD) on synthetic data for a single seed. Simpler variant
    without cross-seed aggregation.

Helper Functions
----------------

f_cubic(X)
    Cubic test function: f(x) = 5*x1³ + 2*x11² + 10*x21 (adapts to dimensionality).

fstar(X)
    Indicator-based test function: f(x) = x1 * x10 * 1_{x15 > 0} (adapts to dims).

Method Variants
---------------

- **RFM Baseline**: Recursive Feature Machines with M as identity matrix (no metric learning)
- **RFM Full**: Recursive Feature Machines with learned full metric matrix M
- **RFM ARD**: Recursive Feature Machines with Automatic Relevance Determination (diagonal M with learned scales)
- **GP Diag**: Gaussian Process with diagonal metric (ARD kernel)
- **GP Full**: Gaussian Process with full learned metric matrix

Output Structure
----------------

Results saved to src/Fig/curse_of_dimensionality/d_{dim}/seed/:
- synth_data/seed_0/: Metric matrix heatmaps for seed 0
- RMSE/seed/: RMSE arrays (.npy) and plots with error bands
- alignment/seed/: Kernel alignment metrics (.npy) and plots
"""

def train_and_plot_synthetic_ARD_seed(list_n, test_n=750, T=10, T_gp=1000, norm_control=False, dim=100):
    """
    Train RFM (ARD) and GP models on synthetic data sampled from a Gaussian process  across multiple seeds.

    For seeds [0,1,2,3,4], generate synthetic data with rotated and aligned variants:
    - For each n in list_n, train RFM baseline/full (ARD=True) and GP (diag/full)
    - Compute RMSE and kernel alignment metrics (centered and uncentered)
    - Save visualizations for seed=0 only
    - Aggregate results across seeds (mean, std) and save plots

    Parameters
    ----------
    list_n : sequence[int]
        Training set sizes to evaluate.
    test_n : int, default=750
        Number of test points.
    T : int, default=10
        RFM hyperparameter.
    T_gp : int, default=1000
        GP training iterations.
    norm_control : bool, default=False
        Normalization control in RFM.
    dim : int, default=100
        Input dimensionality.

    Output
    ------
    - src/Fig/curse_of_dimensionality/d_{dim}/synth_data/seed_0/rot_n{n}_ARD.png
        Metric matrix heatmaps (rotated data, seed=0)
    - src/Fig/curse_of_dimensionality/d_{dim}/synth_data/seed_0/align_n{n}_ARD.png
        Metric matrix heatmaps (aligned data, seed=0)
    - src/Fig/curse_of_dimensionality/d_{dim}/alignment/seed/data_synth_*_ARD.npy
        Kernel alignment arrays across all (seed, n) pairs
    - src/Fig/curse_of_dimensionality/d_{dim}/RMSE/seed/*_ARD.png
        RMSE and alignment plots with error bands
    """

    # set the see
    np.random.seed(0)
    torch.manual_seed(0)

    os.makedirs(f"src/Fig/curse_of_dimensionality/d_{dim}/seed/synth_data", exist_ok=True)
    os.makedirs(f"src/Fig/curse_of_dimensionality/d_{dim}/seed/RMSE", exist_ok=True)
    os.makedirs(f"src/Fig/curse_of_dimensionality/d_{dim}/seed/alignment", exist_ok=True)
    os.makedirs(f"src/Fig/curse_of_dimensionality/d_{dim}/seed/synth_data/seed_0", exist_ok=True)

    os.makedirs(f"src/Fig/curse_of_dimensionality/d_{dim}/seed/alignment/seed", exist_ok=True)
    os.makedirs(f"src/Fig/curse_of_dimensionality/d_{dim}/seed/RMSE/seed", exist_ok=True)

    list_rmse_rfm_rot = []
    list_rmse_rfm_rot_base = []
    list_rmse_rfm_align = []
    list_rmse_rfm_align_base = []
    list_rmse_gp_rot = []
    list_rmse_gp_rot_full = []
    list_rmse_gp_align = []
    list_rmse_gp_align_full = []

    list_align_centered_rfm_rot = []
    list_align_centered_rfm_align = []
    list_align_centered_rfm_rot_base = []
    list_align_centered_rfm_align_base = []
    list_align_centered_gp_rot = []
    list_align_centered_gp_rot_full = []
    list_align_centered_gp_align = []
    list_align_centered_gp_align_full = []

    list_align_rfm_rot = []
    list_align_rfm_align = []
    list_align_rfm_rot_base = []
    list_align_rfm_align_base = []
    list_align_gp_rot = []
    list_align_gp_rot_full = []
    list_align_gp_align = []
    list_align_gp_align_full = []

    list_seed = [0, 1, 2, 3, 4]  # seeds for shuffling the data
    # list_seed = [0]  # seeds for shuffling the data
    for seed in list_seed:
        print(f"Seed: {seed}")
    # create the train and test data outside the loop with the highest n, then just select the first n points for each n in list_n
        X_train_rot_full, y_train_rot_full, X_test_rot, y_test_rot, M_true_rot = create_synth_joint(
            n=int(max(list_n)), d=dim, m_test=test_n, gamma=1, var=1.0, rotate=True, seed=seed
        )
        X_train_align_full, y_train_align_full, X_test_align, y_test_align, M_true_align = create_synth_joint(
            n=int(max(list_n)), d=dim, m_test=test_n, gamma=1, var=1.0, rotate=False, seed=seed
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
                X_train=X_train_rot, y_train=y_train_rot.flatten(), T = T, gamma=1.0, eps=1e-3, lam=1e-3, K_true=None, norm_control=norm_control, baseline=True, ARD=True
            )
            model_rfm_rot = RFM(
                X_train=X_train_rot, y_train=y_train_rot.flatten(), T = T, gamma=1.0, eps=1e-3, lam=1e-3, K_true=None, norm_control=norm_control, baseline=False, ARD=True
            )
            model_rfm_align_base = RFM(
                X_train=X_train_align, y_train=y_train_align.flatten(), T = T, gamma=1.0, eps=1e-3, lam=1e-3, K_true=None, norm_control=norm_control, baseline=True, ARD=True
            )
            model_rfm_align = RFM(
                X_train=X_train_align, y_train=y_train_align.flatten(), T = T, gamma=1.0, eps=1e-3, lam=1e-3, K_true=None, norm_control=norm_control, baseline=False, ARD=True
            )

            model_rfm_rot_base.fit()
            model_rfm_rot.fit()
            model_rfm_align_base.fit()
            model_rfm_align.fit()

            list_rmse_rfm_rot_base.append(model_rfm_rot_base.rmse(X_test_rot, y_test_rot.flatten()))
            list_rmse_rfm_rot.append(model_rfm_rot.rmse(X_test_rot, y_test_rot.flatten()))
            list_rmse_rfm_align_base.append(model_rfm_align_base.rmse(X_test_align, y_test_align.flatten()))
            list_rmse_rfm_align.append(model_rfm_align.rmse(X_test_align, y_test_align.flatten()))

            list_align_centered_rfm_rot_base.append(kernel_alignment_centered(K1=K_true_rot, K2=K_mah(X1=X_train_rot_full, X2=X_train_rot_full, M=model_rfm_rot_base.M_rfm, gamma=1, var=1.0)))
            list_align_centered_rfm_rot.append(kernel_alignment_centered(K1=K_true_rot, K2=K_mah(X1=X_train_rot_full, X2=X_train_rot_full, M=model_rfm_rot.M_rfm, gamma=1, var=1.0)))
            list_align_centered_rfm_align_base.append(kernel_alignment_centered(K1=K_true_align, K2=K_mah(X1=X_train_align_full, X2=X_train_align_full, M=model_rfm_align_base.M_rfm, gamma=1, var=1.0)))
            list_align_centered_rfm_align.append(kernel_alignment_centered(K1=K_true_align, K2=K_mah(X1=X_train_align_full, X2=X_train_align_full, M=model_rfm_align.M_rfm, gamma=1, var=1.0)))

            list_align_rfm_rot_base.append(kernel_alignment(K1=K_true_rot, K2=K_mah(X1=X_train_rot_full, X2=X_train_rot_full, M=model_rfm_rot_base.M_rfm, gamma=1, var=1.0)))
            list_align_rfm_rot.append(kernel_alignment(K1=K_true_rot, K2=K_mah(X1=X_train_rot_full, X2=X_train_rot_full, M=model_rfm_rot.M_rfm, gamma=1, var=1.0))) 
            list_align_rfm_align_base.append(kernel_alignment(K1=K_true_align, K2=K_mah(X1=X_train_align_full, X2=X_train_align_full, M=model_rfm_align_base.M_rfm, gamma=1, var=1.0)))
            list_align_rfm_align.append(kernel_alignment(K1=K_true_align, K2=K_mah(X1=X_train_align_full, X2=X_train_align_full, M=model_rfm_align.M_rfm, gamma=1, var=1.0)))

            print("Alignment centered RFM rot base: ", list_align_centered_rfm_rot_base[-1], "Alignment centered RFM rot: ", list_align_centered_rfm_rot[-1], "Alignment RFM rot base: ", list_align_rfm_rot_base[-1], "Alignment RFM rot: ", list_align_rfm_rot[-1])
            print("Alignment centered RFM align base: ", list_align_centered_rfm_align_base[-1], "Alignment centered RFM align: ", list_align_centered_rfm_align[-1], "Alignment RFM align base: ", list_align_rfm_align_base[-1], "Alignment RFM align: ", list_align_rfm_align[-1])
            # save the M in 2x3 plots (rot: full, diag: RFM base, RFM, GP diag, GP full; align: full, diag: RFM base, RFM, GP diag, GP full)
        
            model_gp_rot_full, likelihood_rot_full, K_gp_rot_full, _, M_gp_rot_full  = train_gp(
                T=T_gp, X_train=torch.tensor(X_train_rot, dtype=torch.float64), y_train=torch.tensor(y_train_rot, dtype=torch.float64), X_test=None, y_test=None, full_metric=True,K_true=None
            )
            model_gp_align_full, likelihood_align_full, K_gp_align_full, _, M_gp_align_full  = train_gp(
                T=T_gp, X_train=torch.tensor(X_train_align, dtype=torch.float64), y_train=torch.tensor(y_train_align, dtype=torch.float64), X_test=None, y_test=None, full_metric=True,K_true=None
            )
            model_gp_rot, likelihood_rot, K_gp_rot, _, M_gp_rot  = train_gp(
                T=T_gp, X_train=torch.tensor(X_train_rot, dtype=torch.float64), y_train=torch.tensor(y_train_rot, dtype=torch.float64), X_test=None, y_test=None, full_metric=False,K_true=None
            )
            model_gp_align, likelihood_align, K_gp_align, _, M_gp_align  = train_gp(
                T=T_gp, X_train=torch.tensor(X_train_align, dtype=torch.float64), y_train=torch.tensor(y_train_align, dtype=torch.float64), X_test=None, y_test=None, full_metric=False,K_true=None
            )

            model_gp_rot_full.eval(); likelihood_rot_full.eval(); model_gp_align_full.eval(); likelihood_align_full.eval(); model_gp_rot.eval(); likelihood_rot.eval(); model_gp_align.eval(); likelihood_align.eval()
            with torch.no_grad(), gpytorch.settings.fast_pred_var():
                y_pred_rot_full = likelihood_rot_full(model_gp_rot_full(torch.tensor(X_test_rot, dtype=torch.float64)))
                y_pred_align_full = likelihood_align_full(model_gp_align_full(torch.tensor(X_test_align, dtype=torch.float64)))
                y_pred_rot = likelihood_rot(model_gp_rot(torch.tensor(X_test_rot, dtype=torch.float64)))
                y_pred_align = likelihood_align(model_gp_align(torch.tensor(X_test_align, dtype=torch.float64)))

            list_rmse_gp_rot_full.append(torch.sqrt(torch.mean((y_pred_rot_full.mean - torch.tensor(y_test_rot.flatten(), dtype=torch.float64))**2)).item())
            list_rmse_gp_align_full.append(torch.sqrt(torch.mean((y_pred_align_full.mean - torch.tensor(y_test_align.flatten(), dtype=torch.float64))**2)).item())
            list_rmse_gp_rot.append(torch.sqrt(torch.mean((y_pred_rot.mean - torch.tensor(y_test_rot.flatten(), dtype=torch.float64))**2)).item())
            list_rmse_gp_align.append(torch.sqrt(torch.mean((y_pred_align.mean - torch.tensor(y_test_align.flatten(), dtype=torch.float64))**2)).item())


            list_align_centered_gp_rot_full.append(kernel_alignment_centered(K1=K_true_rot, K2=K_mah(X1=X_train_rot_full, X2=X_train_rot_full, M=M_gp_rot_full, gamma=1, var=1.0)))
            list_align_centered_gp_align_full.append(kernel_alignment_centered(K1=K_true_align, K2=K_mah(X1=X_train_align_full, X2=X_train_align_full, M=M_gp_align_full, gamma=1, var=1.0)))
            list_align_centered_gp_rot.append(kernel_alignment_centered(K1=K_true_rot, K2=K_mah(X1=X_train_rot_full, X2=X_train_rot_full, M=M_gp_rot, gamma=1, var=1.0)))
            list_align_centered_gp_align.append(kernel_alignment_centered(K1=K_true_align, K2=K_mah(X1=X_train_align_full, X2=X_train_align_full, M=M_gp_align, gamma=1, var=1.0)))

            list_align_gp_rot_full.append(kernel_alignment(K1=K_true_rot, K2=K_mah(X1=X_train_rot_full, X2=X_train_rot_full, M=M_gp_rot_full, gamma=1, var=1.0)))
            list_align_gp_align_full.append(kernel_alignment(K1=K_true_align, K2=K_mah(X1=X_train_align_full, X2=X_train_align_full, M=M_gp_align_full, gamma=1, var=1.0)))
            list_align_gp_rot.append(kernel_alignment(K1=K_true_rot, K2=K_mah(X1=X_train_rot_full, X2=X_train_rot_full, M=M_gp_rot, gamma=1, var=1.0)))
            list_align_gp_align.append(kernel_alignment(K1=K_true_align, K2=K_mah(X1=X_train_align_full, X2=X_train_align_full, M=M_gp_align, gamma=1, var=1.0)))

            titles_rot = [
                "Rotated - GP Diagonal Metric",
                "Rotated - GP Full Metric",
                "Rotated - RFM Baseline",
                "Rotated - RFM",
                "Rotated - True M",
            ]
            titles_align = [
                "Aligned - GP Diagonal Metric",
                "Aligned - GP Full Metric",
                "Aligned - RFM Baseline",
                "Aligned - RFM",
                "Aligned - True M",
            ]

            mats_rot = [
                M_gp_rot,
                M_gp_rot_full,
                model_rfm_rot_base.M_rfm,
                model_rfm_rot.M_rfm,
                M_true_rot,
            ]
            mats_align = [
                M_gp_align,
                M_gp_align_full,
                model_rfm_align_base.M_rfm,
                model_rfm_align.M_rfm,
                M_true_align,
            ]

            # make this figure just for the seed=0
            if seed != 0:
                continue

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

            # remove the last empty subplot 
            axes[-1].set_visible(False)

            plt.suptitle(f"Synthetic Data (M true rot) - n={n}", fontsize=20, fontweight='bold', y=1.02)

            plt.savefig(f"src/Fig/curse_of_dimensionality/d_{dim}/synth_data/seed_{seed}/rot_n{n}_ARD.png", dpi=300, bbox_inches="tight")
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

            axes[-1].set_visible(False)
            plt.suptitle(f"Synthetic Data (M true align) - n={n}", fontsize=20, fontweight='bold', y=1.02)
            plt.savefig(f"src/Fig/curse_of_dimensionality/d_{dim}/synth_data/seed_{seed}/align_n{n}_ARD.png", dpi=300, bbox_inches="tight")
            plt.close()

    # compute grouped mean/std across seeds for each n in list_n
    def _grouped_stats(values, num_groups):
        arr = np.asarray(values)
        if arr.size == 0:
            return np.full(num_groups, np.nan), np.full(num_groups, np.nan)
        means = np.array([arr[i::num_groups].mean() for i in range(num_groups)])
        stds = np.array([arr[i::num_groups].std() for i in range(num_groups)])
        return means, stds

    num_n = len(list_n)

    # RMSE lists -> (mean, std)
    mean_rmse_rfm_rot, std_rmse_rfm_rot = _grouped_stats(list_rmse_rfm_rot, num_n)
    mean_rmse_rfm_rot_base, std_rmse_rfm_rot_base = _grouped_stats(list_rmse_rfm_rot_base, num_n)
    mean_rmse_rfm_align, std_rmse_rfm_align = _grouped_stats(list_rmse_rfm_align, num_n)
    mean_rmse_rfm_align_base, std_rmse_rfm_align_base = _grouped_stats(list_rmse_rfm_align_base, num_n)

    mean_rmse_gp_rot, std_rmse_gp_rot = _grouped_stats(list_rmse_gp_rot, num_n)
    mean_rmse_gp_rot_full, std_rmse_gp_rot_full = _grouped_stats(list_rmse_gp_rot_full, num_n)
    mean_rmse_gp_align, std_rmse_gp_align = _grouped_stats(list_rmse_gp_align, num_n)
    mean_rmse_gp_align_full, std_rmse_gp_align_full = _grouped_stats(list_rmse_gp_align_full, num_n)

    # Alignment lists -> (mean, std)
    mean_align_rfm_rot, std_align_rfm_rot = _grouped_stats(list_align_rfm_rot, num_n)
    mean_align_rfm_rot_base, std_align_rfm_rot_base = _grouped_stats(list_align_rfm_rot_base, num_n)
    mean_align_rfm_align, std_align_rfm_align = _grouped_stats(list_align_rfm_align, num_n)
    mean_align_rfm_align_base, std_align_rfm_align_base = _grouped_stats(list_align_rfm_align_base, num_n)

    mean_align_gp_rot, std_align_gp_rot = _grouped_stats(list_align_gp_rot, num_n)
    mean_align_gp_rot_full, std_align_gp_rot_full = _grouped_stats(list_align_gp_rot_full, num_n)
    mean_align_gp_align, std_align_gp_align = _grouped_stats(list_align_gp_align, num_n)
    mean_align_gp_align_full, std_align_gp_align_full = _grouped_stats(list_align_gp_align_full, num_n)
        
    # Centered Alignment lists -> (mean, std)
    mean_align_centered_rfm_rot, std_align_centered_rfm_rot = _grouped_stats(list_align_centered_rfm_rot, num_n)
    mean_align_centered_rfm_rot_base, std_align_centered_rfm_rot_base = _grouped_stats(list_align_centered_rfm_rot_base, num_n) 
    mean_align_centered_rfm_align, std_align_centered_rfm_align = _grouped_stats(list_align_centered_rfm_align, num_n)
    mean_align_centered_rfm_align_base, std_align_centered_rfm_align_base = _grouped_stats(list_align_centered_rfm_align_base, num_n)

    mean_align_centered_gp_rot, std_align_centered_gp_rot = _grouped_stats(list_align_centered_gp_rot, num_n)
    mean_align_centered_gp_rot_full, std_align_centered_gp_rot_full = _grouped_stats(list_align_centered_gp_rot_full, num_n)
    mean_align_centered_gp_align, std_align_centered_gp_align = _grouped_stats(list_align_centered_gp_align, num_n)
    mean_align_centered_gp_align_full, std_align_centered_gp_align_full = _grouped_stats(list_align_centered_gp_align_full, num_n)

    # save the alignment data into a numpy array
    np.save(f"src/Fig/curse_of_dimensionality/d_{dim}/alignment/seed/data_synth_rot_ARD.npy", np.array([list_align_rfm_rot_base, list_align_rfm_rot, list_align_gp_rot, list_align_gp_rot_full]))
    np.save(f"src/Fig/curse_of_dimensionality/d_{dim}/alignment/seed/data_synth_align_ARD.npy", np.array([list_align_rfm_align_base, list_align_rfm_align, list_align_gp_align, list_align_gp_align_full]))
    np.save(f"src/Fig/curse_of_dimensionality/d_{dim}/alignment/seed/data_synth_rot_centered_ARD.npy", np.array([list_align_centered_rfm_rot_base, list_align_centered_rfm_rot, list_align_centered_gp_rot, list_align_centered_gp_rot_full]))
    np.save(f"src/Fig/curse_of_dimensionality/d_{dim}/alignment/seed/data_synth_align_centered_ARD.npy", np.array([list_align_centered_rfm_align_base, list_align_centered_rfm_align, list_align_centered_gp_align, list_align_centered_gp_align_full]))
    # save the data into a numpy array
    np.save(f"src/Fig/curse_of_dimensionality/d_{dim}/RMSE/seed/data_synth_rot_ARD.npy", np.array([list_rmse_rfm_rot_base, list_rmse_rfm_rot, list_rmse_gp_rot, list_rmse_gp_rot_full]))
    np.save(f"src/Fig/curse_of_dimensionality/d_{dim}/RMSE/seed/data_synth_align_ARD.npy", np.array([list_rmse_rfm_align_base, list_rmse_rfm_align, list_rmse_gp_align, list_rmse_gp_align_full]))


    # plot the RMSE over n
    plt.figure(figsize=(16, 8))
    plt.subplot(1, 2, 1)
    plt.plot(list_n, mean_rmse_rfm_rot_base, label="RFM Baseline", marker='o', color='orange')
    plt.fill_between(list_n, np.array(mean_rmse_rfm_rot_base)-np.array(std_rmse_rfm_rot_base), np.array(mean_rmse_rfm_rot_base)+np.array(std_rmse_rfm_rot_base), alpha=0.2, color='orange')
    plt.plot(list_n, mean_rmse_rfm_rot, label="RFM", marker='o', color='blue')
    plt.fill_between(list_n, np.array(mean_rmse_rfm_rot)-np.array(std_rmse_rfm_rot), np.array(mean_rmse_rfm_rot)+np.array(std_rmse_rfm_rot), alpha=0.2, color='blue')
    plt.plot(list_n, mean_rmse_gp_rot, label="GP Diag", marker='x', color='green')
    plt.fill_between(list_n, np.array(mean_rmse_gp_rot)-np.array(std_rmse_gp_rot), np.array(mean_rmse_gp_rot)+np.array(std_rmse_gp_rot), alpha=0.2, color='green')
    plt.plot(list_n, mean_rmse_gp_rot_full, label="GP Full", marker='x', color='red')
    plt.fill_between(list_n, np.array(mean_rmse_gp_rot_full)-np.array(std_rmse_gp_rot_full), np.array(mean_rmse_gp_rot_full)+np.array(std_rmse_gp_rot_full), alpha=0.2, color='red')
    plt.xlabel("Number of training points (n)", fontsize=14, fontweight='bold')
    plt.ylabel("RMSE", fontsize=14, fontweight='bold')
    # plt.yscale("log")
    plt.grid()
    # plt.ylim(bottom=1e-1, top=2*1e1)
    plt.legend()
    plt.title("Rotated Data", fontsize=16, fontweight='bold')
    plt.subplot(1, 2, 2)
    plt.plot(list_n, mean_rmse_rfm_align_base, label="RFM Baseline", marker='o', color='orange')
    plt.fill_between(list_n, np.array(mean_rmse_rfm_align_base)-np.array(std_rmse_rfm_align_base), np.array(mean_rmse_rfm_align_base)+np.array(std_rmse_rfm_align_base), alpha=0.2, color='orange')
    plt.plot(list_n, mean_rmse_rfm_align, label="RFM", marker='o', color='blue')
    plt.fill_between(list_n, np.array(mean_rmse_rfm_align)-np.array(std_rmse_rfm_align), np.array(mean_rmse_rfm_align)+np.array(std_rmse_rfm_align), alpha=0.2, color='blue')
    plt.plot(list_n, mean_rmse_gp_align, label="GP Diag", marker='x', color='green')
    plt.fill_between(list_n, np.array(mean_rmse_gp_align)-np.array(std_rmse_gp_align), np.array(mean_rmse_gp_align)+np.array(std_rmse_gp_align), alpha=0.2, color='green')
    plt.plot(list_n, mean_rmse_gp_align_full, label="GP Full", marker='x', color='red')
    plt.fill_between(list_n, np.array(mean_rmse_gp_align_full)-np.array(std_rmse_gp_align_full), np.array(mean_rmse_gp_align_full)+np.array(std_rmse_gp_align_full), alpha=0.2, color='red')
    plt.xlabel("Number of training points (n)", fontsize=14, fontweight='bold')
    plt.ylabel("RMSE", fontsize=14, fontweight='bold')
    # plt.yscale("log")
    # plt.ylim(bottom=1e-1, top=2*1e1)
    plt.legend()
    plt.title("Aligned Data", fontsize=16, fontweight='bold')
    plt.grid()
    plt.tight_layout()
    plt.savefig(f"src/Fig/curse_of_dimensionality/d_{dim}/RMSE/seed/RMSE_vs_n_synth_data_ARD.png")
    plt.close()

    # plot the kernel alignment over n
    plt.figure(figsize=(16, 8))
    plt.subplot(1, 2, 1)
    plt.plot(list_n, mean_align_rfm_rot_base, label="RFM Baseline", marker='o', color='orange')
    plt.fill_between(list_n, np.array(mean_align_rfm_rot_base)-np.array(std_align_rfm_rot_base), np.array(mean_align_rfm_rot_base)+np.array(std_align_rfm_rot_base), alpha=0.2, color='orange')
    plt.plot(list_n, mean_align_rfm_rot, label="RFM", marker='o', color='blue')
    plt.fill_between(list_n, np.array(mean_align_rfm_rot)-np.array(std_align_rfm_rot), np.array(mean_align_rfm_rot)+np.array(std_align_rfm_rot), alpha=0.2, color='blue')
    plt.plot(list_n, mean_align_gp_rot, label="GP Diag", marker='x', color='green')
    plt.fill_between(list_n, np.array(mean_align_gp_rot)-np.array(std_align_gp_rot), np.array(mean_align_gp_rot)+np.array(std_align_gp_rot), alpha=0.2, color='green')
    plt.plot(list_n, mean_align_gp_rot_full, label="GP Full", marker='x', color='red')
    plt.fill_between(list_n, np.array(mean_align_gp_rot_full)-np.array(std_align_gp_rot_full), np.array(mean_align_gp_rot_full)+np.array(std_align_gp_rot_full), alpha=0.2, color='red')
    plt.xlabel("Number of training points (n)", fontsize=14, fontweight='bold')
    plt.ylabel("Kernel Alignment", fontsize=14, fontweight='bold')
    plt.grid()
    # plt.ylim(bottom=0.5, top=1.02)
    plt.legend()
    plt.title("Rotated Data", fontsize=16, fontweight='bold')
    plt.subplot(1, 2, 2)
    plt.plot(list_n, mean_align_rfm_align_base, label="RFM Baseline", marker='o', color='orange')
    plt.fill_between(list_n, np.array(mean_align_rfm_align_base)-np.array(std_align_rfm_align_base), np.array(mean_align_rfm_align_base)+np.array(std_align_rfm_align_base), alpha=0.2, color='orange')
    plt.plot(list_n, mean_align_rfm_align, label="RFM", marker='o', color='blue')
    plt.fill_between(list_n, np.array(mean_align_rfm_align)-np.array(std_align_rfm_align), np.array(mean_align_rfm_align)+np.array(std_align_rfm_align), alpha=0.2, color='blue')
    plt.plot(list_n, mean_align_gp_align, label="GP Diag", marker='x', color='green')
    plt.fill_between(list_n, np.array(mean_align_gp_align)-np.array(std_align_gp_align), np.array(mean_align_gp_align)+np.array(std_align_gp_align), alpha=0.2, color='green')
    plt.plot(list_n, mean_align_gp_align_full, label="GP Full", marker='x', color='red')
    plt.fill_between(list_n, np.array(mean_align_gp_align_full)-np.array(std_align_gp_align_full), np.array(mean_align_gp_align_full)+np.array(std_align_gp_align_full), alpha=0.2, color='red')
    plt.xlabel("Number of training points (n)", fontsize=14, fontweight='bold')
    plt.ylabel("Kernel Alignment", fontsize=14, fontweight='bold')
    # plt.ylim(bottom=0.5, top=1.02)
    plt.grid()
    plt.legend()
    plt.title("Aligned Data", fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f"src/Fig/curse_of_dimensionality/d_{dim}/alignment/seed/Alignment_vs_n_synth_data_ARD.png")
    plt.close()

    # plot the kernel alignment over n
    plt.figure(figsize=(18, 8))
    plt.subplot(1, 2, 1)
    plt.plot(list_n, mean_align_centered_rfm_rot_base, label="RFM Baseline", marker='o', color='orange')
    plt.fill_between(list_n, np.array(mean_align_centered_rfm_rot_base)-np.array(std_align_centered_rfm_rot_base), np.array(mean_align_centered_rfm_rot_base)+np.array(std_align_centered_rfm_rot_base), alpha=0.2, color='orange')
    plt.plot(list_n, mean_align_centered_rfm_rot, label="RFM", marker='o', color='blue')
    plt.fill_between(list_n, np.array(mean_align_centered_rfm_rot)-np.array(std_align_centered_rfm_rot), np.array(mean_align_centered_rfm_rot)+np.array(std_align_centered_rfm_rot), alpha=0.2, color='blue')
    plt.plot(list_n, mean_align_centered_gp_rot, label="GP Diag", marker='x', color='green')
    plt.fill_between(list_n, np.array(mean_align_centered_gp_rot)-np.array(std_align_centered_gp_rot), np.array(mean_align_centered_gp_rot)+np.array(std_align_centered_gp_rot), alpha=0.2, color='green')
    plt.plot(list_n, mean_align_centered_gp_rot_full, label="GP Full", marker='x', color='red')
    plt.fill_between(list_n, np.array(mean_align_centered_gp_rot_full)-np.array(std_align_centered_gp_rot_full), np.array(mean_align_centered_gp_rot_full)+np.array(std_align_centered_gp_rot_full), alpha=0.2, color='red')
    plt.xlabel("Number of training points (n)", fontsize=14, fontweight='bold')
    plt.ylabel("Kernel Centered Alignment", fontsize=14, fontweight='bold')
    plt.grid()
    # plt.ylim(bottom=0.5, top=1.02)
    plt.legend()
    plt.title("Rotated Data", fontsize=16, fontweight='bold')
    plt.subplot(1, 2, 2)
    plt.plot(list_n, mean_align_centered_rfm_align_base, label="RFM Baseline", marker='o', color='orange')
    plt.fill_between(list_n, np.array(mean_align_centered_rfm_align_base)-np.array(std_align_centered_rfm_align_base), np.array(mean_align_centered_rfm_align_base)+np.array(std_align_centered_rfm_align_base), alpha=0.2, color='orange')
    plt.plot(list_n, mean_align_centered_rfm_align, label="RFM", marker='o', color='blue')
    plt.fill_between(list_n, np.array(mean_align_centered_rfm_align)-np.array(std_align_centered_rfm_align), np.array(mean_align_centered_rfm_align)+np.array(std_align_centered_rfm_align), alpha=0.2, color='blue')
    plt.plot(list_n, mean_align_centered_gp_align, label="GP Diag", marker='x', color='green')
    plt.fill_between(list_n, np.array(mean_align_centered_gp_align)-np.array(std_align_centered_gp_align), np.array(mean_align_centered_gp_align)+np.array(std_align_centered_gp_align), alpha=0.2, color='green')
    plt.plot(list_n, mean_align_centered_gp_align_full, label="GP Full", marker='x', color='red')
    plt.fill_between(list_n, np.array(mean_align_centered_gp_align_full)-np.array(std_align_centered_gp_align_full), np.array(mean_align_centered_gp_align_full)+np.array(std_align_centered_gp_align_full), alpha=0.2, color='red')
    plt.xlabel("Number of training points (n)", fontsize=14, fontweight='bold')
    plt.ylabel("Kernel Centered Alignment", fontsize=14, fontweight='bold')
    # plt.ylim(bottom=0.5, top=1.02)
    plt.grid()
    plt.legend()
    plt.title("Aligned Data", fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f"src/Fig/curse_of_dimensionality/d_{dim}/alignment/seed/Centered_alignment_vs_n_synth_data_ARD.png")
    plt.close()

    
def f_cubic(X):
    # this function is, f(x) = 5 * x1^3 + 2 * x11^2 + 10 * x21
    if X.shape[1] < 3:
        # raise ValueError("d must be at least 3")
        # just use a dimension, use just x2
        return (5 * X[:, 1])[:, None]
    
    return (5 * X[:, 0]**3 + 2 * X[:, 10]**2 + 10 * X[:, 20])[:, None]   

def fstar(X):
    # this function is, f(x) = x1 * x10 * 1_{x50 > 0}
    if X.shape[1] < 15:
        # just use a dimension, use just x2
        return (X[:, 1] * (X[:, 1] > 0))[:,None]
    return (X[:, 0] * X[:, 9] * (X[:, 14] > 0))[:,None] 

def train_and_plot_gen_ARD_seed(list_n, desc, test_n=750, T=10, T_gp=1000, norm_control=False, dim=100):
    """
    Train RFM (ARD) and GP models on generative tasks across multiple seeds.

    For each problem in `desc` ("cubic", "fstar") and seed in [0,1,2,3,4]:
    - Generate random data with the given seed
    - For each n in list_n, train RFM baseline, RFM full, and GP (diag/full)
    - Compute RMSE and save visualizations (seed=0 only)
    - Aggregate results across seeds (mean, std) and save plots

    Parameters
    ----------
    list_n : sequence[int]
        Training set sizes to evaluate.
    desc : sequence[str]
        Target problems: "cubic" or "fstar".
    test_n : int, default=750
        Number of test points.
    T : int, default=10
        RFM hyperparameter.
    T_gp : int, default=1000
        GP training iterations.
    norm_control : bool, default=False
        Normalization control in RFM.
    dim : int, default=100
        Input dimensionality.

    Output
    ------
    - src/Fig/curse_of_dimensionality/d_{dim}/{des}/seed_0/n{n}.png
        Metric matrix heatmaps for seed 0
    - src/Fig/curse_of_dimensionality/d_{dim}/RMSE/seed/data_{des}_ARD.npy
        RMSE arrays across seeds and n values
    - src/Fig/curse_of_dimensionality/d_{dim}/RMSE/seed/RMSE_vs_n_{des}_data_ARD.png
        RMSE plots with error bands
    """

    # set the seed
    
    torch.manual_seed(0)

    os.makedirs(f"src/Fig/curse_of_dimensionality/d_{dim}/seed/synth_data", exist_ok=True)
    os.makedirs(f"src/Fig/curse_of_dimensionality/d_{dim}/seed/RMSE", exist_ok=True)
    os.makedirs(f"src/Fig/curse_of_dimensionality/d_{dim}/seed/alignment", exist_ok=True)
    os.makedirs(f"src/Fig/curse_of_dimensionality/d_{dim}/seed/synth_data/seed_0", exist_ok=True)
    os.makedirs(f"src/Fig/curse_of_dimensionality/d_{dim}/seed/cubic/seed_0", exist_ok=True)
    os.makedirs(f"src/Fig/curse_of_dimensionality/d_{dim}/fstar/seed_0", exist_ok=True)

    os.makedirs(f"src/Fig/curse_of_dimensionality/d_{dim}/seed/alignment/seed", exist_ok=True)
    os.makedirs(f"src/Fig/curse_of_dimensionality/d_{dim}/seed/RMSE/seed", exist_ok=True)


    for des in desc:
        # for each description, create new lists to store the rmse values
        print(f"Description: {des}")
        list_rmse_rfm = []
        list_rmse_rfm_base = []
        list_rmse_gp = []
        list_rmse_gp_full = []


        list_seed = [0, 1, 2, 3, 4]  # seeds for shuffling the data
        for seed in list_seed:
            print(f"Seed: {seed}")
            np.random.seed(seed)
            # create the train and test data outside the loop with the highest n, then just select the first n points for each n in list_n
            X_train_full = np.random.uniform(-1, 1, size=(int(max(list_n)), dim))
            X_test = np.random.uniform(-1, 1, size=(test_n, dim))
            if des == "cubic":
                func = f_cubic
            elif des == "fstar":
                func = fstar 

            y_test = func(X_test)

            for n in list_n:
                print(f"Number of training points: {n}")
                X_train = X_train_full[:n, :]
                y_train = func(X_train) 
                
                # initialize the RFM models (baseline and full) with the same hyperparameters, except for the baseline flag
                model_rfm_base = RFM(
                    X_train=X_train, y_train=y_train.flatten(), T = T, gamma=1.0, eps=1e-3, lam=1e-3, K_true=None, norm_control=norm_control, baseline=True, ARD=True
                )
                model_rfm = RFM(
                    X_train=X_train, y_train=y_train.flatten(), T = T, gamma=1.0, eps=1e-3, lam=1e-3, K_true=None, norm_control=norm_control, baseline=False, ARD=True
                )


                model_rfm_base.fit()
                model_rfm.fit()

                list_rmse_rfm_base.append(model_rfm_base.rmse(X_test, y_test.flatten()))
                list_rmse_rfm.append(model_rfm.rmse(X_test, y_test.flatten()))
 
                # train the GP models (full and diag)
                model_gp_full, likelihood_full, K_gp_full, _, M_gp_full  = train_gp(
                    T=T_gp, X_train=torch.tensor(X_train, dtype=torch.float64), y_train=torch.tensor(y_train, dtype=torch.float64), X_test=None, y_test=None, full_metric=True,K_true=None
                )
                model_gp, likelihood_gp, K_gp, _, M_gp  = train_gp(
                    T=T_gp, X_train=torch.tensor(X_train, dtype=torch.float64), y_train=torch.tensor(y_train, dtype=torch.float64), X_test=None, y_test=None, full_metric=False,K_true=None
                )

                # make predictions on the test set
                model_gp_full.eval(); likelihood_full.eval(); model_gp.eval(); likelihood_gp.eval()
                with torch.no_grad(), gpytorch.settings.fast_pred_var():
                    y_pred_full = likelihood_full(model_gp_full(torch.tensor(X_test, dtype=torch.float64)))
                    y_pred = likelihood_gp(model_gp(torch.tensor(X_test, dtype=torch.float64)))

                list_rmse_gp_full.append(torch.sqrt(torch.mean((y_pred_full.mean - torch.tensor(y_test.flatten(), dtype=torch.float64))**2)).item())
                list_rmse_gp.append(torch.sqrt(torch.mean((y_pred.mean - torch.tensor(y_test.flatten(), dtype=torch.float64))**2)).item())

                titles = [
                "GP - Diag Metric",
                "GP - Full Metric",
                "RFM Baseline",
                "RFM"
            ]

                mats_ = [
                    M_gp,
                    M_gp_full,
                    model_rfm_base.M_rfm,
                    model_rfm.M_rfm
                ]
                # make this figure just for the seed=0
                if seed != 0:
                    continue

                if des == "randmat":
                    tit_plt = "Randmat K[0:20]"
                elif des == "fstar":
                    # tit_plt = "Fstar y = x1 * x10 * 1_{x15 > 0}"
                    tit_plt = "Fstar y = x1 * 1_{x1 > 0}"
                elif des == "cubic":
                    # tit_plt = "Cubic y = 5*x1^3 + 2*x11^2 + 10*x21"
                    tit_plt = "Cubic y = 5*x1"

                fig, axes = plt.subplots(2, 2, figsize=(18, 12), constrained_layout=True)
                axes = axes.ravel()

                im_last = None
                for ax, M, title in zip(axes, mats_, titles):
                    # create a heatmap of the metric matrix M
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

                fig.canvas.draw()  # importantissimo: forza il layout finale

                # take only the plotting axes (no separate colorbar axes)
                plot_axes = [ax for ax in axes if ax.get_visible()]

                # bounding box 
                bbox = mtransforms.Bbox.union([ax.get_position() for ax in plot_axes])
                cx = (bbox.x0 + bbox.x1) / 2.0

                # center the title on the grid of plots
                fig.suptitle(f"{tit_plt} -- n={n}", fontsize=20, fontweight='bold',
                            x=cx, y=1.02, ha='center')
                
                plt.savefig(f"src/Fig/curse_of_dimensionality/d_{dim}/{des}/seed_0/n{n}.png", dpi=300, bbox_inches="tight")
                plt.close()


        # compute grouped mean/std across seeds for each n in list_n
        def _grouped_stats(values, num_groups):
            arr = np.asarray(values)
            if arr.size == 0:
                return np.full(num_groups, np.nan), np.full(num_groups, np.nan)
            means = np.array([arr[i::num_groups].mean() for i in range(num_groups)])
            stds = np.array([arr[i::num_groups].std() for i in range(num_groups)])
            return means, stds

        num_n = len(list_n)

        # RMSE lists -> (mean, std)
        mean_rmse_rfm, std_rmse_rfm = _grouped_stats(list_rmse_rfm, num_n)
        mean_rmse_rfm_base, std_rmse_rfm_base = _grouped_stats(list_rmse_rfm_base, num_n)

        mean_rmse_gp, std_rmse_gp = _grouped_stats(list_rmse_gp, num_n)
        mean_rmse_gp_full, std_rmse_gp_full = _grouped_stats(list_rmse_gp_full, num_n)

        # save the data into a numpy array
        np.save(f"src/Fig/curse_of_dimensionality/d_{dim}/RMSE/seed/data_{des}_ARD.npy", np.array([list_rmse_rfm_base, list_rmse_rfm, list_rmse_gp, list_rmse_gp_full]))

        # plot the RMSE over n
        plt.figure(figsize=(16, 8))
        plt.plot(list_n, mean_rmse_rfm_base, label="RFM Baseline", marker='o', color='orange')
        plt.fill_between(list_n, np.array(mean_rmse_rfm_base)-np.array(std_rmse_rfm_base), np.array(mean_rmse_rfm_base)+np.array(std_rmse_rfm_base), alpha=0.2, color='orange')
        plt.plot(list_n, mean_rmse_rfm, label="RFM", marker='o', color='blue')
        plt.fill_between(list_n, np.array(mean_rmse_rfm)-np.array(std_rmse_rfm), np.array(mean_rmse_rfm)+np.array(std_rmse_rfm), alpha=0.2, color='blue')
        plt.plot(list_n, mean_rmse_gp, label="GP Diag", marker='x', color='green')
        plt.fill_between(list_n, np.array(mean_rmse_gp)-np.array(std_rmse_gp), np.array(mean_rmse_gp)+np.array(std_rmse_gp), alpha=0.2, color='green')
        plt.plot(list_n, mean_rmse_gp_full, label="GP Full", marker='x', color='red')
        plt.fill_between(list_n, np.array(mean_rmse_gp_full)-np.array(std_rmse_gp_full), np.array(mean_rmse_gp_full)+np.array(std_rmse_gp_full), alpha=0.2, color='red')
        plt.xlabel("Number of training points (n)", fontsize=14, fontweight='bold')
        plt.ylabel("RMSE", fontsize=14, fontweight='bold')
        # plt.yscale("log")
        plt.grid()
        # plt.ylim(bottom=1e-1, top=2*1e1)
        plt.title(f"{des} data", fontsize=16, fontweight='bold')
        plt.legend()
        plt.tight_layout()
        plt.savefig(f"src/Fig/curse_of_dimensionality/d_{dim}/RMSE/seed/RMSE_vs_n_{des}_data_ARD.png")
        plt.close()



def train_and_plot_synthetic_seed(list_n, test_n=750, T=10, norm_control=False, dim=100):
    """
    Train and evaluate RFM models on synthetic data sampled from a Gaussian process.

    For seed=0, generate synthetic data with rotated and aligned versions:
    - For each n in list_n, train RFM (non-ARD) on both variants
    - Compute RMSE and kernel alignment metrics
    - Save metric matrix heatmaps and aggregated results

    Parameters
    ----------
    list_n : sequence[int]
        Training set sizes to evaluate.
    test_n : int, default=750
        Number of test points.
    T : int, default=10
        RFM hyperparameter.ù
    norm_control : bool, default=False
        Normalization control in RFM.
    dim : int, default=100
        Input dimensionality.

    Output
    ------
    - src/Fig/curse_of_dimensionality/d_{dim}/synth_data/seed_0/rot_n{n}.png
        RFM vs true metric heatmaps (rotated data)
    - src/Fig/curse_of_dimensionality/d_{dim}/synth_data/seed_0/align_n{n}.png
        RFM vs true metric heatmaps (aligned data)
    - src/Fig/curse_of_dimensionality/d_{dim}/alignment/seed/data_synth_*.npy
        Kernel alignment metrics (centered and uncentered)
    - src/Fig/curse_of_dimensionality/d_{dim}/RMSE/seed/data_synth_*.npy
        RMSE results for rotated and aligned variants
    """
    # set the seed
    np.random.seed(0)
    torch.manual_seed(0)

    os.makedirs(f"src/Fig/curse_of_dimensionality/d_{dim}/seed/synth_data", exist_ok=True)
    os.makedirs(f"src/Fig/curse_of_dimensionality/d_{dim}/seed/RMSE", exist_ok=True)
    os.makedirs(f"src/Fig/curse_of_dimensionality/d_{dim}/seed/alignment", exist_ok=True)
    os.makedirs(f"src/Fig/curse_of_dimensionality/d_{dim}/seed/synth_data/seed_0", exist_ok=True)

    os.makedirs(f"src/Fig/curse_of_dimensionality/d_{dim}/seed/alignment/seed", exist_ok=True)
    os.makedirs(f"src/Fig/curse_of_dimensionality/d_{dim}/seed/RMSE/seed", exist_ok=True)

    list_rmse_rfm_rot = []
    list_rmse_rfm_align = []

    list_align_centered_rfm_rot = []
    list_align_centered_rfm_align = []

    list_align_rfm_rot = []
    list_align_rfm_align = []

    list_seed = [0, 1, 2, 3, 4]  # seeds for shuffling the data 
    for seed in list_seed:
        print(f"Seed: {seed}")
    # create the train and test data outside the loop with the highest n, then just select the first n points for each n in list_n
        X_train_rot_full, y_train_rot_full, X_test_rot, y_test_rot, M_true_rot = create_synth_joint(
            n=int(max(list_n)), d=dim, m_test=test_n, gamma=1, var=1.0, rotate=True, seed=seed
        )
        X_train_align_full, y_train_align_full, X_test_align, y_test_align, M_true_align = create_synth_joint(
            n=int(max(list_n)), d=dim, m_test=test_n, gamma=1, var=1.0, rotate=False, seed=seed
        )

        K_true_rot = K_mah(X1=X_train_rot_full, X2=X_train_rot_full, M=M_true_rot, gamma=1, var=1.0)  
        K_true_align = K_mah(X1=X_train_align_full, X2=X_train_align_full, M=M_true_align, gamma=1, var=1.0)

        for n in list_n:
            print(f"Number of training points: {n}")
            # select the first n points
            X_train_rot = X_train_rot_full[:n, :]
            y_train_rot = y_train_rot_full[:n]
            X_train_align = X_train_align_full[:n, :]
            y_train_align = y_train_align_full[:n]

            # initialize the RFM models (baseline and full) with the same hyperparameters, except for the baseline flag
            model_rfm_rot = RFM(
                X_train=X_train_rot, y_train=y_train_rot.flatten(), T = T, gamma=1.0, eps=1e-3, lam=1e-3, K_true=None, norm_control=norm_control, baseline=False, ARD=False
            )

            model_rfm_align = RFM(
                X_train=X_train_align, y_train=y_train_align.flatten(), T = T, gamma=1.0, eps=1e-3, lam=1e-3, K_true=None, norm_control=norm_control, baseline=False, ARD=False
            )

            model_rfm_rot.fit()
            model_rfm_align.fit()

            # compute the rmse on the test set
            list_rmse_rfm_rot.append(model_rfm_rot.rmse(X_test_rot, y_test_rot.flatten()))
            list_rmse_rfm_align.append(model_rfm_align.rmse(X_test_align, y_test_align.flatten()))

            list_align_centered_rfm_rot.append(kernel_alignment_centered(K1=K_true_rot, K2=K_mah(X1=X_train_rot_full, X2=X_train_rot_full, M=model_rfm_rot.M_rfm, gamma=1, var=1.0)))
            list_align_centered_rfm_align.append(kernel_alignment_centered(K1=K_true_align, K2=K_mah(X1=X_train_align_full, X2=X_train_align_full, M=model_rfm_align.M_rfm, gamma=1, var=1.0)))

            list_align_rfm_rot.append(kernel_alignment(K1=K_true_rot, K2=K_mah(X1=X_train_rot_full, X2=X_train_rot_full, M=model_rfm_rot.M_rfm, gamma=1, var=1.0))) 
            list_align_rfm_align.append(kernel_alignment(K1=K_true_align, K2=K_mah(X1=X_train_align_full, X2=X_train_align_full, M=model_rfm_align.M_rfm, gamma=1, var=1.0)))

            # save the M in 2x3 plots (rot: full, diag: RFM base, RFM, GP diag, GP full; align: full, diag: RFM base, RFM, GP diag, GP full)

            titles_rot = [
                "Rotated - RFM",
                "Rotated - True M",
            ]
            titles_align = [
                "Aligned - RFM",
                "Aligned - True M",
            ]

            mats_rot = [
                model_rfm_rot.M_rfm,
                M_true_rot,
            ]
            mats_align = [
                model_rfm_align.M_rfm,
                M_true_align,
            ]

            # make this figure just for the seed=0
            if seed != 0:
                continue

            fig, axes = plt.subplots(1,2, figsize=(12, 7), constrained_layout=True)
            axes = axes.ravel()

            im_last = None
            for ax, M, title in zip(axes, mats_rot, titles_rot):
                # create a heatmap of the metric matrix M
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
                cbar.ax.tick_params(labelsize=10)
                im_last = im

            # remove the last empty subplot 
            # axes[-1].set_visible(False)

            plt.suptitle(f"Synthetic Data (M true rot) - n={n}", fontsize=20, fontweight='bold', y=1.1)

            plt.savefig(f"src/Fig/curse_of_dimensionality/d_{dim}/synth_data/seed_{seed}/rot_n{n}.png", dpi=300, bbox_inches="tight")
            plt.close()


            fig, axes = plt.subplots(1, 2, figsize=(12, 7), constrained_layout=True)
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
                # make the colorbar bit smaller
                cbar.ax.tick_params(labelsize=10)
                im_last = im

            # axes[-1].set_visible(False)
            plt.suptitle(f"Synthetic Data (M true align) - n={n}", fontsize=20, fontweight='bold', y=1.1)
            plt.savefig(f"src/Fig/curse_of_dimensionality/d_{dim}/synth_data/seed_{seed}/align_n{n}.png", dpi=300, bbox_inches="tight")
            plt.close()


    # save the alignment data into a numpy array
    np.save(f"src/Fig/curse_of_dimensionality/d_{dim}/alignment/seed/data_synth_rot.npy", np.array([list_align_rfm_rot]))
    np.save(f"src/Fig/curse_of_dimensionality/d_{dim}/alignment/seed/data_synth_align.npy", np.array([list_align_rfm_align]))
    np.save(f"src/Fig/curse_of_dimensionality/d_{dim}/alignment/seed/data_synth_rot_centered.npy", np.array([list_align_centered_rfm_rot]))
    np.save(f"src/Fig/curse_of_dimensionality/d_{dim}/alignment/seed/data_synth_align_centered.npy", np.array([list_align_centered_rfm_align]))
    # save the data into a numpy array
    np.save(f"src/Fig/curse_of_dimensionality/d_{dim}/RMSE/seed/data_synth_rot.npy", np.array([list_rmse_rfm_rot]))
    np.save(f"src/Fig/curse_of_dimensionality/d_{dim}/RMSE/seed/data_synth_align.npy", np.array([list_rmse_rfm_align]))



