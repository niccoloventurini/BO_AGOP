import torch
import gpytorch
import numpy as np
from utils import K_mah, RFM, train_gp, create_synth_joint, kernel_alignment
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.ticker import MultipleLocator, FuncFormatter


def train_and_plot_synthetic(list_n, test_n=750, T=10, T_gp=1000, norm_control=False, dim=100):

    # set the seed
    np.random.seed(0)
    torch.manual_seed(0)

    # create the train and test data outside the loop with the highest n, then just select the first n points for each n in list_n
    X_train_rot_full, y_train_rot_full, X_test_rot, y_test_rot, M_true_rot = create_synth_joint(
        n=max(list_n), d=dim, m_test=test_n, gamma=1, var=1.0, rotate=True, seed=0
    )
    X_train_align_full, y_train_align_full, X_test_align, y_test_align, M_true_align = create_synth_joint(
        n=max(list_n), d=dim, m_test=test_n, gamma=1, var=1.0, rotate=False, seed=0
    )

    # divide the data by the sqrt of the dimension to avoid large values in high dimensions
    X_train_rot_full = X_train_rot_full / np.sqrt(dim)
    X_test_rot = X_test_rot / np.sqrt(dim)
    X_train_align_full = X_train_align_full / np.sqrt(dim)
    X_test_align = X_test_align / np.sqrt(dim)

    list_rmse_rfm_rot = []
    list_rmse_rfm_rot_base = []
    list_rmse_rfm_align = []
    list_rmse_rfm_align_base = []
    list_rmse_gp_rot_full = []
    list_rmse_gp_align_full = []
    list_rmse_gp_rot = []
    list_rmse_gp_align = []

    list_align_rfm_rot = []
    list_align_rfm_align = []
    list_align_rfm_rot_base = []
    list_align_rfm_align_base = []
    list_align_gp_rot_full = []
    list_align_gp_align_full = []
    list_align_gp_rot = []
    list_align_gp_align = []

    for n in list_n:
        print(f"Number of training points: {n}")

        # create synthetic data
        # X_train_rot, y_train_rot, X_test_rot, y_test_rot, M_true_rot = create_synth_joint(
        #     n=n, d=dim, m_test=test_n, gamma=1, var=1.0, rotate=True, seed=0
        # )
        # X_train_align, y_train_align, X_test_align, y_test_align, M_true_align = create_synth_joint(
        #     n=n, d=dim, m_test=test_n, gamma=1, var=1.0, rotate=False, seed=0
        # )
        X_train_rot = X_train_rot_full[:n, :]
        y_train_rot = y_train_rot_full[:n]
        X_train_align = X_train_align_full[:n, :]
        y_train_align = y_train_align_full[:n]

        K_true_rot = K_mah(X1=X_train_rot, X2=X_train_rot, M=M_true_rot, gamma=1, var=1.0)  
        K_true_align = K_mah(X1=X_train_align, X2=X_train_align, M=M_true_align, gamma=1, var=1.0)

        model_rfm_rot_base = RFM(
            X_train=X_train_rot, y_train=y_train_rot.flatten(), T = T, gamma=1.0, eps=1e-3, lam=1e-3, K_true=K_true_rot, norm_control=norm_control, baseline=True
        )
        model_rfm_rot = RFM(
            X_train=X_train_rot, y_train=y_train_rot.flatten(), T = T, gamma=1.0, eps=1e-3, lam=1e-3, K_true=K_true_rot, norm_control=norm_control, baseline=False
        )
        model_rfm_align_base = RFM(
            X_train=X_train_align, y_train=y_train_align.flatten(), T = T, gamma=1.0, eps=1e-3, lam=1e-3, K_true=K_true_align, norm_control=norm_control, baseline=True
        )
        model_rfm_align = RFM(
            X_train=X_train_align, y_train=y_train_align.flatten(), T = T, gamma=1.0, eps=1e-3, lam=1e-3, K_true=K_true_align, norm_control=norm_control, baseline=False
        )

        model_rfm_rot_base.fit()
        model_rfm_rot.fit()
        model_rfm_align_base.fit()
        model_rfm_align.fit()

        list_rmse_rfm_rot_base.append(model_rfm_rot_base.rmse(X_test_rot, y_test_rot.flatten()))
        list_rmse_rfm_rot.append(model_rfm_rot.rmse(X_test_rot, y_test_rot.flatten()))
        list_rmse_rfm_align_base.append(model_rfm_align_base.rmse(X_test_align, y_test_align.flatten()))
        list_rmse_rfm_align.append(model_rfm_align.rmse(X_test_align, y_test_align.flatten()))

        list_align_rfm_rot_base.append(kernel_alignment(K1=K_true_rot, K2=K_mah(X1=X_train_rot, X2=X_train_rot, M=model_rfm_rot_base.M_rfm, gamma=1, var=1.0)))
        list_align_rfm_rot.append(kernel_alignment(K1=K_true_rot, K2=K_mah(X1=X_train_rot, X2=X_train_rot, M=model_rfm_rot.M_rfm, gamma=1, var=1.0)))
        list_align_rfm_align_base.append(kernel_alignment(K1=K_true_align, K2=K_mah(X1=X_train_align, X2=X_train_align, M=model_rfm_align_base.M_rfm, gamma=1, var=1.0)))
        list_align_rfm_align.append(kernel_alignment(K1=K_true_align, K2=K_mah(X1=X_train_align, X2=X_train_align, M=model_rfm_align.M_rfm, gamma=1, var=1.0)))

        model_gp_rot_full, likelihood_rot_full, K_gp_rot_full, _, M_gp_rot_full  = train_gp(
            T=T_gp, X_train=torch.tensor(X_train_rot, dtype=torch.float32), y_train=torch.tensor(y_train_rot, dtype=torch.float32), X_test=None, y_test=None, full_metric=True,K_true=K_true_rot
        )
        model_gp_align_full, likelihood_align_full, K_gp_align_full, _, M_gp_align_full  = train_gp(
            T=T_gp, X_train=torch.tensor(X_train_align, dtype=torch.float32), y_train=torch.tensor(y_train_align, dtype=torch.float32), X_test=None, y_test=None, full_metric=True,K_true=K_true_align
        )
        model_gp_rot, likelihood_rot, K_gp_rot, _, M_gp_rot  = train_gp(
            T=T_gp, X_train=torch.tensor(X_train_rot, dtype=torch.float32), y_train=torch.tensor(y_train_rot, dtype=torch.float32), X_test=None, y_test=None, full_metric=False,K_true=K_true_rot
        )
        model_gp_align, likelihood_align, K_gp_align, _, M_gp_align  = train_gp(
            T=T_gp, X_train=torch.tensor(X_train_align, dtype=torch.float32), y_train=torch.tensor(y_train_align, dtype=torch.float32), X_test=None, y_test=None, full_metric=False,K_true=K_true_align
        )

        model_gp_rot_full.eval(); likelihood_rot_full.eval(); model_gp_align_full.eval(); likelihood_align_full.eval(); model_gp_rot.eval(); likelihood_rot.eval(); model_gp_align.eval(); likelihood_align.eval()
        with torch.no_grad(), gpytorch.settings.fast_pred_var():
            y_pred_rot_full = likelihood_rot_full(model_gp_rot_full(torch.tensor(X_test_rot, dtype=torch.float32)))
            y_pred_align_full = likelihood_align_full(model_gp_align_full(torch.tensor(X_test_align, dtype=torch.float32)))
            y_pred_rot = likelihood_rot(model_gp_rot(torch.tensor(X_test_rot, dtype=torch.float32)))
            y_pred_align = likelihood_align(model_gp_align(torch.tensor(X_test_align, dtype=torch.float32)))

        list_rmse_gp_rot_full.append(torch.sqrt(torch.mean((y_pred_rot_full.mean - torch.tensor(y_test_rot.flatten(), dtype=torch.float32))**2)).item())
        list_rmse_gp_align_full.append(torch.sqrt(torch.mean((y_pred_align_full.mean - torch.tensor(y_test_align.flatten(), dtype=torch.float32))**2)).item())
        list_rmse_gp_rot.append(torch.sqrt(torch.mean((y_pred_rot.mean - torch.tensor(y_test_rot.flatten(), dtype=torch.float32))**2)).item())
        list_rmse_gp_align.append(torch.sqrt(torch.mean((y_pred_align.mean - torch.tensor(y_test_align.flatten(), dtype=torch.float32))**2)).item())


        list_align_gp_rot_full.append(kernel_alignment(K1=K_true_rot, K2=K_gp_rot_full))
        list_align_gp_align_full.append(kernel_alignment(K1=K_true_align, K2=K_gp_align_full))
        list_align_gp_rot.append(kernel_alignment(K1=K_true_rot, K2=K_gp_rot))
        list_align_gp_align.append(kernel_alignment(K1=K_true_align, K2=K_gp_align))


        # save the M in 2x3 plots (rot: full, diag: RFM base, RFM, GP diag, GP full; align: full, diag: RFM base, RFM, GP diag, GP full)
    
        titles_rot = [
            "Rotated - Diag Metric GP",
            "Rotated - RFM Baseline",
            "Rotated - Full Metric GP",
            "Rotated - RFM",
            "Rotated - True M",
        ]
        titles_align = [
            "Aligned - Diag Metric GP",
            "Aligned - RFM Baseline",
            "Aligned - Full Metric GP",
            "Aligned - RFM",
            "Aligned - True M",
        ]

        mats_rot = [
            M_gp_rot,
            model_rfm_rot_base.M_rfm,
            M_gp_rot_full,
            model_rfm_rot.M_rfm,
            M_true_rot,
        ]
        mats_align = [
            M_gp_align,
            model_rfm_align_base.M_rfm,
            M_gp_align_full,
            model_rfm_align.M_rfm,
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
            ax.xaxis.set_major_locator(MultipleLocator(20))
            ax.yaxis.set_major_locator(MultipleLocator(20))
            ax.set_xlabel("Dimension", fontsize=14)
            ax.set_ylabel("Dimension", fontsize=14)
            # fig.colorbar(im, ax=ax)
            cbar = fig.colorbar(im, ax=ax)
            cbar.ax.tick_params(labelsize=14)
            im_last = im

        # remove the last empty subplot 
        axes[-1].set_visible(False)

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
            ax.xaxis.set_major_locator(MultipleLocator(20))
            ax.yaxis.set_major_locator(MultipleLocator(20))
            ax.set_xlabel("Dimension", fontsize=14)
            ax.set_ylabel("Dimension", fontsize=14)
            cbar = fig.colorbar(im, ax=ax)
            cbar.ax.tick_params(labelsize=14)
            im_last = im

        axes[-1].set_visible(False)
        plt.suptitle(f"Synthetic Data (M true align) - n={n}", fontsize=20, fontweight='bold', y=1.02)
        plt.savefig(f"src/Fig/curse_of_dimensionality/d_{dim}/synth_data/align_n{n}.png", dpi=300, bbox_inches="tight")
        plt.close()

        


    # plot the RMSE over n
    plt.figure(figsize=(14, 8))
    plt.subplot(1, 2, 1)
    plt.plot(list_n, list_rmse_rfm_rot_base, label="RFM Baseline", marker='o')
    plt.plot(list_n, list_rmse_rfm_rot, label="RFM", marker='o')
    plt.plot(list_n, list_rmse_gp_rot, label="GP Diag Metric", marker='x')
    plt.plot(list_n, list_rmse_gp_rot_full, label="GP Full Metric", marker='x')
    plt.xlabel("Number of training points (n)", fontsize=14, fontweight='bold')
    plt.ylabel("RMSE", fontsize=14, fontweight='bold')
    plt.yscale("log")
    plt.ylim(bottom=1e-1, top=2*1e1)
    plt.legend()
    plt.title("Rotated Data", fontsize=16, fontweight='bold')
    plt.subplot(1, 2, 2)
    plt.plot(list_n, list_rmse_rfm_align_base, label="RFM Baseline", marker='o')
    plt.plot(list_n, list_rmse_rfm_align, label="RFM", marker='o')
    plt.plot(list_n, list_rmse_gp_align, label="GP Diag Metric", marker='x')
    plt.plot(list_n, list_rmse_gp_align_full, label="GP Full Metric", marker='x')
    plt.xlabel("Number of training points (n)", fontsize=14, fontweight='bold')
    plt.ylabel("RMSE", fontsize=14, fontweight='bold')
    plt.yscale("log")
    plt.ylim(bottom=1e-1, top=2*1e1)
    plt.legend()
    plt.title("Aligned Data", fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f"src/Fig/curse_of_dimensionality/d_{dim}/RMSE/RMSE_vs_n_synth_data.png")
    plt.close()

    # plot the kernel alignment over n
    plt.figure(figsize=(14, 8))
    plt.subplot(1, 2, 1)
    plt.plot(list_n, list_align_rfm_rot_base, label="RFM Baseline", marker='o')
    plt.plot(list_n, list_align_rfm_rot, label="RFM", marker='o')
    plt.plot(list_n, list_align_gp_rot, label="GP Diag Metric", marker='x')
    plt.plot(list_n, list_align_gp_rot_full, label="GP Full Metric", marker='x')
    plt.xlabel("Number of training points (n)", fontsize=14, fontweight='bold')
    plt.ylabel("Kernel Alignment", fontsize=14, fontweight='bold')
    plt.ylim(bottom=0.5, top=1.05)
    plt.legend()
    plt.title("Rotated Data", fontsize=16, fontweight='bold')
    plt.subplot(1, 2, 2)
    plt.plot(list_n, list_align_rfm_align_base, label="RFM Baseline", marker='o')
    plt.plot(list_n, list_align_rfm_align, label="RFM", marker='o')
    plt.plot(list_n, list_align_gp_align, label="GP Diag Metric", marker='x')
    plt.plot(list_n, list_align_gp_align_full, label="GP Full Metric", marker='x')
    plt.xlabel("Number of training points (n)", fontsize=14, fontweight='bold')
    plt.ylabel("Kernel Alignment", fontsize=14, fontweight='bold')
    plt.ylim(bottom=0.5, top=1.05)
    plt.legend()
    plt.title("Aligned Data", fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f"src/Fig/curse_of_dimensionality/d_{dim}/alignment/Alignment_vs_n_synth_data.png")
    plt.close()

    # save the alignment data into a numpy array
    np.save(f"src/Fig/curse_of_dimensionality/d_{dim}/alignment/data_synth_rot.npy", np.array([list_align_rfm_rot_base, list_align_rfm_rot, list_align_gp_rot, list_align_gp_rot_full]))
    np.save(f"src/Fig/curse_of_dimensionality/d_{dim}/alignment/data_synth_align.npy", np.array([list_align_rfm_align_base, list_align_rfm_align, list_align_gp_align, list_align_gp_align_full]))
    # save the data into a numpy array
    np.save(f"src/Fig/curse_of_dimensionality/d_{dim}/RMSE/data_synth_rot.npy", np.array([list_rmse_rfm_rot_base, list_rmse_rfm_rot, list_rmse_gp_rot, list_rmse_gp_rot_full]))
    np.save(f"src/Fig/curse_of_dimensionality/d_{dim}/RMSE/data_synth_align.npy", np.array([list_rmse_rfm_align_base, list_rmse_rfm_align, list_rmse_gp_align, list_rmse_gp_align_full]))