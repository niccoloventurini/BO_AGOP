from xml.parsers.expat import model
import numpy as np
from utils import RFM, train_gp
import matplotlib.pyplot as plt
import torch
import gpytorch
from matplotlib.ticker import MultipleLocator
from matplotlib.colors import TwoSlopeNorm
import matplotlib.transforms as mtransforms

def f_cubic(X):
    # this function is, f(x) = 5 * x1^3 + 2 * x11^2 + 10 * x21
    if X.shape[1] < 3:
        raise ValueError("d must be at least 3")
    
    return (5 * X[:, 0]**3 + 2 * X[:, 10]**2 + 10 * X[:, 20])[:, None]   

def fstar(X):
    # this function is, f(x) = x1 * x10 * 1_{x50 > 0}
    return (X[:, 0] * X[:, 9] * (X[:, 14] > 0))[:,None] 

# device = "cuda" if torch.cuda.is_available() else "cpu"
device = "cpu"
# true_K = torch.randn((10, 1), requires_grad=False, device=device)
true_K = np.random.randn(20, 1)
randmat = lambda X: (X[:, :20] @ true_K[: X.shape[1], :]).reshape(-1, 1)

def train_and_plot_gen(list_n, desc, test_n=750, T=10, T_gp=1000, norm_control=False, dim=100):

    # create the dataset with the higher n, then just select the first n points for each n in list_n
    np.random.seed(0)
    torch.manual_seed(0)
    X_full = np.random.normal(size=(max(list_n), dim))
    X_test = np.random.normal(size=(test_n, dim))

    # divide the dataset by the sqrt of the dimension to keep the variance constant
    X_full = X_full / np.sqrt(dim)
    X_test = X_test / np.sqrt(dim)

    for des in desc:
        print(f"Running for function: {des}")
        if des == "cubic":
            func = f_cubic
        elif des == "fstar":
            func = fstar
        elif des == "randmat":
            func = randmat
        
        list_rmse_rfm = []
        list_rmse_rfm_base = []

        list_rmse_gp = []
        list_rmse_gp_full = []

        for n in list_n:
            print(f"Running for n = {n}, desc = {des}")
            X_train = X_full[:n, :]
            y_train = func(X_train) 
            y_test = func(X_test)

            model_rfm = RFM(X_train=X_train, y_train=y_train.flatten(), T=T, gamma=1.0, eps=1e-12, lam=1e-3, K_true=None, norm_control=norm_control, baseline=False
            )
            
            model_rfm_base = RFM(
                X_train=X_train, y_train=y_train.flatten(), T=T, gamma=1.0, eps=1e-12, lam=1e-3, K_true=None, norm_control=norm_control, baseline=True
            )

            model_rfm.fit()
            model_rfm_base.fit()

            list_rmse_rfm.append(model_rfm.rmse(X_test, y_test.flatten()))
            list_rmse_rfm_base.append(model_rfm_base.rmse(X_test, y_test.flatten()))

            print(f"RFM Base RMSE: {list_rmse_rfm_base[-1]:.4f}")
            print(f"RFM RMSE: {list_rmse_rfm[-1]:.4f}")
            

            print("Training GP...")
            model_gp, likelihood, _, _, M_gp = train_gp(
                T=T_gp, X_train=torch.tensor(X_train, dtype=torch.float32), y_train=torch.tensor(y_train, dtype=torch.float32), X_test=None, y_test=None, full_metric=False, K_true=None
                )
            model_gp_full, likelihood_full, _, _, M_gp_full = train_gp(
                T=T_gp, X_train=torch.tensor(X_train, dtype=torch.float32), y_train=torch.tensor(y_train, dtype=torch.float32), X_test=None, y_test=None, full_metric=True, K_true=None
                )
            
            model_gp.eval(); model_gp_full.eval(); likelihood.eval(); likelihood_full.eval()
            with torch.no_grad(), gpytorch.settings.fast_pred_var():
                pred_test = likelihood(model_gp(torch.tensor(X_test, dtype=torch.float32)))
                mean_test = pred_test.mean
                rmse_test = torch.sqrt(torch.mean((torch.tensor(y_test, dtype=torch.float32) - mean_test)**2))
                list_rmse_gp.append(rmse_test.item())

                pred_test_full = likelihood_full(model_gp_full(torch.tensor(X_test, dtype=torch.float32)))
                mean_test_full = pred_test_full.mean
                rmse_test_full = torch.sqrt(torch.mean((torch.tensor(y_test, dtype=torch.float32) - mean_test_full)**2))
                list_rmse_gp_full.append(rmse_test_full.item())

            # Save the M matrices in a 2x3 plot (RFM base, RFM, GP diag, GP full)

            titles = [
                "RFM Baseline",
                "RFM",
                "GP - Diag Metric",
                "GP - Full Metric"
            ]

            Ms = [
                model_rfm_base.M_rfm,
                model_rfm.M_rfm,
                M_gp,
                M_gp_full
            ]

            if des == "randmat":
                tit_plt = "Randmat K[0:20]"
            elif des == "fstar":
                tit_plt = "Fstar y = x1 * x10 * 1_{x15 > 0}"
            elif des == "cubic":
                tit_plt = "Cubic y = 5*x1^3 + 2*x11^2 + 10*x21"

            fig, axes = plt.subplots(2, 2, figsize=(18, 12), constrained_layout=True)
            axes = axes.ravel()

            for ax, M, title in zip(axes, Ms, titles):
                all_vals = M.ravel()
                v = np.nanpercentile(np.abs(all_vals), 100) 
                v += 1e-3
                norm = TwoSlopeNorm(vmin=-v, vcenter=0.0, vmax=v)
                im = ax.imshow(M, cmap="bwr", norm=norm, interpolation="nearest", aspect="equal")
                ax.set_title(title, fontsize=14, fontweight='bold')
                ax.xaxis.set_major_locator(MultipleLocator(20))
                ax.yaxis.set_major_locator(MultipleLocator(20))
                ax.set_xlabel("Dimension", fontsize=14)
                ax.set_ylabel("Dimension", fontsize=14)
                # fig.colorbar(im, ax=ax)
                cbar = fig.colorbar(im, ax=ax)
                cbar.ax.tick_params(labelsize=14)
                im_last = im

            # plt.suptitle(f"{tit_plt} -- n={n}", fontsize=20, fontweight='bold', y=1.02, ha='center')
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



        # plot the RMSE curves for RFM (base and non-base) and GP (diag and full)
        plt.figure(figsize=(12, 7))
        plt.plot(list_n, list_rmse_rfm_base, label="RFM Baseline", marker='o')
        plt.plot(list_n, list_rmse_rfm, label="RFM", marker='o')
        plt.plot(list_n, list_rmse_gp, label="GP Diag Metric", marker='x')
        plt.plot(list_n, list_rmse_gp_full, label="GP Full Metric", marker='x')
        plt.xlabel("Number of training points (n)", fontsize=14, fontweight='bold')
        plt.ylabel("RMSE", fontsize=14, fontweight='bold')
        plt.yscale("log")
        plt.ylim(bottom=1e-1, top=2*1e1)
        plt.legend()
        plt.title(f"RMSE over n for {des}", fontsize=16, fontweight='bold')
        plt.grid()  
        plt.savefig(f"src/Fig/curse_of_dimensionality/d_{dim}/RMSE/rmse_over_n_{des}.png", dpi=300, bbox_inches="tight")

        # save the RMSE values in a numpy array
        np.save(f"src/Fig/curse_of_dimensionality/d_{dim}/RMSE/data_{des}.npy", np.array([list_rmse_rfm_base, list_rmse_rfm, list_rmse_gp, list_rmse_gp_full]))



def train_and_plot_gen_ARD(list_n, desc, test_n=750, T=10, T_gp=1000, norm_control=False, dim=100, load_error_data_path=None, desc_loaded_error_data=None):

    # create the dataset with the higher n, then just select the first n points for each n in list_n
    np.random.seed(0)
    torch.manual_seed(0)
    X_full = np.random.normal(size=(max(list_n), dim))
    X_test = np.random.normal(size=(test_n, dim))

    # divide the dataset by the sqrt of the dimension to keep the variance constant
    X_full = X_full / np.sqrt(dim)
    X_test = X_test / np.sqrt(dim)

    for des in desc:
        print(f"Running for function: {des}")
        if des == "cubic":
            func = f_cubic
        elif des == "fstar":
            func = fstar
        elif des == "randmat":
            func = randmat
        
        list_rmse_rfm = []

        for n in list_n:
            print(f"Running for n = {n}, desc = {des}")
            X_train = X_full[:n, :]
            y_train = func(X_train) 
            y_test = func(X_test)

            model_rfm = RFM(X_train=X_train, y_train=y_train.flatten(), T=T, gamma=1.0, eps=1e-12, lam=1e-3, K_true=None, norm_control=norm_control, baseline=False, ARD=True )

            model_rfm.fit()

            list_rmse_rfm.append(model_rfm.rmse(X_test, y_test.flatten()))

            print(f"RFM RMSE: {list_rmse_rfm[-1]:.4f}")
            
            # Save the M matrices in a 2x3 plot (RFM base, RFM, GP diag, GP full)

            titles = [
                "RFM Baseline",
                "RFM",
                "GP - Diag Metric",
                "GP - Full Metric"
            ]

            Ms = [
                model_rfm.M_rfm
            ]

            if des == "randmat":
                tit_plt = "Randmat K[0:20]"
            elif des == "fstar":
                tit_plt = "Fstar y = x1 * x10 * 1_{x15 > 0}"
            elif des == "cubic":
                tit_plt = "Cubic y = 5*x1^3 + 2*x11^2 + 10*x21"

            fig, ax = plt.subplots(1, 1, figsize=(9, 8), constrained_layout=True)

            M = Ms[0]
            all_vals = M.ravel()
            v = np.nanpercentile(np.abs(all_vals), 100)
            v += 1e-3
            norm = TwoSlopeNorm(vmin=-v, vcenter=0.0, vmax=v)
            im = ax.imshow(M, cmap="bwr", norm=norm, interpolation="nearest", aspect="equal")
            ax.set_title("RFM (ARD)", fontsize=14, fontweight='bold')
            # visualize x and y axes, with the dimensions of M
            ax.xaxis.set_major_locator(MultipleLocator(dim / 5))
            ax.yaxis.set_major_locator(MultipleLocator(dim / 5))
            ax.set_xlabel("Dimension", fontsize=14)
            ax.set_ylabel("Dimension", fontsize=14)
            cbar = fig.colorbar(im, ax=ax)
            cbar.ax.tick_params(labelsize=14)
            im_last = im

            fig.canvas.draw()  # force final layout

            # only keep the plotting axis (no separate colorbar axes)
            plot_axes = [ax]

            # bounding box in coordinate figura
            bbox = mtransforms.Bbox.union([ax.get_position() for ax in plot_axes])
            cx = (bbox.x0 + bbox.x1) / 2.0

            # center the title on the grid of plots
            fig.suptitle(f"{tit_plt} -- n={n}", fontsize=20, fontweight='bold',
                        x=cx, y=1.02, ha='center')

            plt.savefig(f"src/Fig/curse_of_dimensionality/d_{dim}/{des}/n{n}_ARD.png", dpi=300, bbox_inches="tight")
            plt.close()


        # save the RMSE values in a numpy array
        np.save(f"src/Fig/curse_of_dimensionality/d_{dim}/RMSE/data_{des}_ARD.npy", np.array([list_rmse_rfm]))

        plt.figure(figsize=(12, 7))
        if load_error_data_path and desc_loaded_error_data:
            # load the RMSE computed from train_and_plot_gen_ARD
            list_rmse_rfm = np.load(f"{load_error_data_path}/rmse_over_n_{des}.npy", allow_pickle=True)
            for i in range(len(list_rmse_rfm)):
                plt.plot(list_n, list_rmse_rfm[i], label=desc_loaded_error_data[i], marker='o')
        plt.plot(list_n, list_rmse_rfm, label="RFM ARD", marker='o')
        plt.xlabel("Number of training points (n)", fontsize=14, fontweight='bold')
        plt.ylabel("RMSE", fontsize=14, fontweight='bold')
        plt.yscale("log")
        # plt.ylim(bottom=1e-1, top=2*1e1)
        plt.legend()
        plt.title(f"RMSE over n for {des}", fontsize=16, fontweight='bold')
        plt.grid()  
        plt.savefig(f"src/Fig/curse_of_dimensionality/d_{dim}/RMSE/rmse_over_n_{des}_ARD.png", dpi=300, bbox_inches="tight")

