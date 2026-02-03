from utils import RFM, train_gp, get_gpy_model, colville_neg, TorchStandardScaler
import torch
import gpytorch
from botorch.acquisition import LogExpectedImprovement
from botorch.acquisition.analytic import UpperConfidenceBound
from botorch.optim import optimize_acqf
from botorch.fit import fit_gpytorch_mll
from gpytorch.mlls import ExactMarginalLogLikelihood
from botorch.models import SingleTaskGP
from tqdm import trange
import copy
import warnings
from gpytorch.utils.warnings import GPInputWarning
import numpy as np
import matplotlib.pyplot as plt
import os

warnings.filterwarnings("ignore", category=GPInputWarning)
warnings.filterwarnings(
    "ignore",
    message="optimizer contains a parameter group with duplicate parameters"
)


def compute_active_set(M_t, threshold=0.05):
    row_norms = torch.linalg.norm(M_t, dim=1)   # shape (D,), L2 norm of each row
    tau = threshold * row_norms.max() # tau threshold
    A_hat_t = [ i for i in range(M_t.shape[0]) if row_norms[i] > tau ] # active set
    return A_hat_t

print(torch.cuda.is_available())

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
dtype = torch.float32
repo_root = "/content/drive/MyDrive/MSc/BO_AGOP"

# list_seed = [0]
list_seed = [0,1,2,3,4]
list_dim = [4,10,20,30,50]
# list_dim = [30,50]#,30,50]
budget = 500
b =  2 # bounds

bool_Laplacian = True  # True for Laplacian kernel, False for Matern kernel

bool_full = True
bool_matern_anisotropic = True  # True for anisotropic Matern, False for isotropic Matern

if bool_Laplacian:
    kernel_type = 'MahalanobisLaplace'
else:
    kernel_type = 'Matern'
print(f"Kernel type: {kernel_type}")


for d in list_dim:    
    folder = os.path.join(
        repo_root,
        "src", "Fig", "BO", "Post_20_it_FULL_colville_norm",
        f"d{d}_colville_{kernel_type}"
    )
    # os.makedirs(folder, exist_ok=True) 
    
    os.makedirs(fr'src\Fig\BO\Post_20_it_FULL_colville_norm\d{d}_colville_{kernel_type}', exist_ok=True)
    bounds = torch.stack([torch.full((d,), -b), torch.full((d,), b)]).to(torch.double)
    # all_idx = set(range(d))

    y_compute_gp_full = torch.tensor([], device=device, dtype=dtype); acq_trend_gp_full = []; regret_gp_full = []
    true_idx_all = []
    max_colville_neg = torch.tensor([], device=device, dtype=dtype)

    for seed in list_seed:
        torch.manual_seed(seed); np.random.seed(seed)

        first_X, first_Y = colville_neg(n=1, d=d, seed=seed)
        first_X = torch.tensor(first_X, device=device, dtype=dtype)
        first_Y = torch.tensor(first_Y, device=device, dtype=dtype).unsqueeze(-1)

        train_X = torch.tensor([], device=device, dtype=dtype); train_X = torch.cat([train_X, first_X])
        train_Y = torch.tensor([], device=device, dtype=dtype); train_Y = torch.cat([train_Y, first_Y])
        yscaler = TorchStandardScaler()
        y_seed = []

        if bool_Laplacian and bool_full:
            train_X = torch.tensor([], device=device, dtype=dtype); train_X = torch.cat([train_X, first_X])
            train_Y = torch.tensor([], device=device, dtype=dtype); train_Y = torch.cat([train_Y, first_Y])
            yscaler = TorchStandardScaler()
            y_seed = []

            for i in trange(budget, desc=f"GP Full dim {d} seed {seed}"):
                # normalize the data
                if train_Y.shape[0] > 5:
                    train_Y_norm = yscaler.fit_transform(train_Y)
                else:
                    train_Y_norm = train_Y    
                # Train GP
                # update each 15 iterations the full metric
                if i % 20 == 0 or i == 0:
                    model_gp_full, likelihood_gp_full, _, _, M_gp_full, gamma_gp_full, _, _, _, _, _ = train_gp(
                        T=250, X_train=train_X.to(dtype=torch.float32), y_train=train_Y_norm.to(dtype=torch.float32), X_test=None, y_test=None, full_metric=True, kernel_type=kernel_type
                    )

                    covar_module = copy.deepcopy(model_gp_full.covar_module)
                    mean_module  = copy.deepcopy(model_gp_full.mean_module)

                gp_full = SingleTaskGP(
                    train_X=train_X.double(),
                    train_Y=train_Y_norm.double(),
                    covar_module=covar_module,
                    mean_module=mean_module,
                )

                gp_full.likelihood = copy.deepcopy(likelihood_gp_full)
                gp_full.eval(); gp_full.likelihood.eval()

                # Train Cost Model
                lei = LogExpectedImprovement(gp_full, best_f=torch.max(train_Y_norm), maximize=True)
                # lei = UpperConfidenceBound(gp_full, beta=1.0, maximize=True)
                new_x, acq_value = optimize_acqf(
                    acq_function=lei,
                    bounds=bounds,
                    q=1,
                    num_restarts=1,
                    raw_samples=1,
                )

                acq_trend_gp_full.append(acq_value.item())
                new_x = new_x.detach().to(device=device, dtype=dtype)
                # Get objective value and cost
                _, new_y = colville_neg(n=1, d=d, seed=seed, Xtr=new_x.cpu().numpy()); new_y = torch.tensor(new_y, device=device, dtype=dtype).unsqueeze(-1)


                # update training points
                train_X = torch.cat([train_X, new_x])
                train_Y = torch.cat([train_Y, new_y])
                y_seed.append(new_y.squeeze())
            y_compute_gp_full = torch.cat([y_compute_gp_full, torch.stack(y_seed)])



        # the max value of the colville negative function is at (1,...,1), which is 0
        _,tmp_max_colville_neg = colville_neg(n=1, d=d, seed=seed, Xtr=np.ones((1,d)))

        max_colville_neg = torch.cat([max_colville_neg, torch.tensor([tmp_max_colville_neg.item()], device=device, dtype=dtype)])
        print(f"Max value of negative Colville dim {d} seed {seed}: ", float(tmp_max_colville_neg))

    if bool_Laplacian and bool_full:
        y_compute_gp_full = y_compute_gp_full.reshape(len(list_seed), budget)
        regret_gp_full = torch.tensor([], device=device, dtype=dtype)
        for se in range(len(list_seed)):
            seed_regret_gp_full = max_colville_neg[se] - y_compute_gp_full[se]
            regret_gp_full = torch.cat([regret_gp_full, seed_regret_gp_full])

        regret_gp_full = np.array(regret_gp_full.cpu()).reshape(len(list_seed), budget)


    n_data={
        'budget': budget,
        'dimension': d,
        'regret_gp_full': regret_gp_full,
        'acq_trend_gp_full': acq_trend_gp_full,
        'y_compute_gp_full': y_compute_gp_full.cpu(),
            }


    data_dir = os.path.join("src", "BO", "Data","Post_20_it_FULL_colville_norm")
    os.makedirs(data_dir, exist_ok=True)
    filename = f"BO_data_d{d}_colville_{kernel_type}.pt"
    save_path = os.path.join(data_dir, filename)

    torch.save(n_data, save_path)

    if bool_full:
        list_min_regret_gp_full = []; list_avg_regret_gp_full = []

    # create a list (budget,len(list_seed)) for avg regret at each iteration, and min regret at each iteration
    # for s in range(len(list_seed)):
    for it in range(budget):
        if bool_full:
            avg_regret_gp_full = np.mean(regret_gp_full[:, :it+1], axis=1)
            list_avg_regret_gp_full.append(avg_regret_gp_full)
            min_regret_gp_full = np.min(regret_gp_full[:, :it+1], axis=1)
            list_min_regret_gp_full.append(min_regret_gp_full)

    if bool_full:
        mean_avg_regret_gp_full = np.mean(np.array(list_avg_regret_gp_full), axis=1); std_avg_regret_gp_full = np.std(np.array(list_avg_regret_gp_full), axis=1)
        mean_min_regret_gp_full = np.mean(np.array(list_min_regret_gp_full), axis=1); std_min_regret_gp_full = np.std(np.array(list_min_regret_gp_full), axis=1)

    path_ = rf'C:\MSc\BO_AGOP\src\BO\Data\Post_20_it_colville_norm\BO_data_d{d}_colville_MahalanobisLaplace.pt'

    data_ = torch.load(path_,weights_only=False)
    regret_gp_ = data_['regret_gp']; regret_rfm_ = data_['regret_rfm']; regret_rfm_ARD_ = data_['regret_rfm_ARD']; regret_rfm_ARD_each_it_ = data_['regret_rfm_ARD_each_it']
    
    list_min_regret_gp_ = np.array([]); list_min_regret_rfm_ = np.array([]); list_min_regret_rfm_ARD_ = np.array([]); list_min_regret_rfm_ARD_each_it_ = np.array([])
    list_avg_regret_gp_ = []; list_avg_regret_rfm_ = []; list_avg_regret_rfm_ARD_ = []; list_avg_regret_rfm_ARD_each_it_ = []

    for s in range(len(list_seed)):
        for it in range(budget):
            min_regret_gp_ = np.min(regret_gp_[s, :it+1]); min_regret_rfm_ = np.min(regret_rfm_[s, :it+1]); min_regret_rfm_ARD_ = np.min(regret_rfm_ARD_[s, :it+1]); min_regret_rfm_ARD_each_it_ = np.min(regret_rfm_ARD_each_it_[s, :it+1])
            avg_regret_gp_ = np.mean(regret_gp_[s, :it+1]); avg_regret_rfm_ = np.mean(regret_rfm_[s, :it+1]); avg_regret_rfm_ARD_ = np.mean(regret_rfm_ARD_[s, :it+1]); avg_regret_rfm_ARD_each_it_ = np.mean(regret_rfm_ARD_each_it_[s, :it+1])

            list_min_regret_gp_ = np.append(list_min_regret_gp_, min_regret_gp_); list_min_regret_rfm_ = np.append(list_min_regret_rfm_, min_regret_rfm_); list_min_regret_rfm_ARD_ = np.append(list_min_regret_rfm_ARD_, min_regret_rfm_ARD_); list_min_regret_rfm_ARD_each_it_ = np.append(list_min_regret_rfm_ARD_each_it_, min_regret_rfm_ARD_each_it_)
            list_avg_regret_gp_.append(avg_regret_gp_); list_avg_regret_rfm_.append(avg_regret_rfm_); list_avg_regret_rfm_ARD_.append(avg_regret_rfm_ARD_); list_avg_regret_rfm_ARD_each_it_.append(avg_regret_rfm_ARD_each_it_)

    list_min_regret_gp_ = list_min_regret_gp_.reshape(5, 500); list_min_regret_rfm_ = list_min_regret_rfm_.reshape(5, 500); list_min_regret_rfm_ARD_ = list_min_regret_rfm_ARD_.reshape(5, 500); list_min_regret_rfm_ARD_each_it_ = list_min_regret_rfm_ARD_each_it_.reshape(5, 500)
    list_avg_regret_gp_ = np.array(list_avg_regret_gp_).reshape(5, 500); list_avg_regret_rfm_ = np.array(list_avg_regret_rfm_).reshape(5, 500); list_avg_regret_rfm_ARD_ = np.array(list_avg_regret_rfm_ARD_).reshape(5, 500); list_avg_regret_rfm_ARD_each_it_ = np.array(list_avg_regret_rfm_ARD_each_it_).reshape(5, 500)
    
    mean_avg_regret_gp = np.mean(list_avg_regret_gp_, axis=0); std_avg_regret_gp = np.std(list_avg_regret_gp_, axis=0)
    mean_avg_regret_rfm = np.mean(list_avg_regret_rfm_, axis=0); std_avg_regret_rfm = np.std(list_avg_regret_rfm_, axis=0)
    mean_avg_regret_rfm_ARD = np.mean(list_avg_regret_rfm_ARD_, axis=0); std_avg_regret_rfm_ARD = np.std(list_avg_regret_rfm_ARD_, axis=0)
    mean_avg_regret_rfm_ARD_each_it = np.mean(list_avg_regret_rfm_ARD_each_it_, axis=0); std_avg_regret_rfm_ARD_each_it = np.std(list_avg_regret_rfm_ARD_each_it_, axis=0)
    mean_min_regret_gp = np.mean(list_min_regret_gp_, axis=0); std_min_regret_gp = np.std(list_min_regret_gp_, axis=0)
    mean_min_regret_rfm = np.mean(list_min_regret_rfm_, axis=0); std_min_regret_rfm = np.std(list_min_regret_rfm_, axis=0)
    mean_min_regret_rfm_ARD = np.mean(list_min_regret_rfm_ARD_, axis=0); std_min_regret_rfm_ARD = np.std(list_min_regret_rfm_ARD_, axis=0)
    mean_min_regret_rfm_ARD_each_it = np.mean(list_min_regret_rfm_ARD_each_it_, axis=0); std_min_regret_rfm_ARD_each_it = np.std(list_min_regret_rfm_ARD_each_it_, axis=0)

    plt.figure(figsize=(12, 8))
    plt.plot(mean_avg_regret_gp, label='GP', color='violet', linewidth=3.5)
    plt.fill_between(range(budget), mean_avg_regret_gp - std_avg_regret_gp, mean_avg_regret_gp + std_avg_regret_gp, color='violet', alpha=0.2)
    if bool_full:
        plt.plot(mean_avg_regret_gp_full, label='GP Full', color='blue', linewidth=3.5)
        plt.fill_between(range(budget), mean_avg_regret_gp_full - std_avg_regret_gp_full, mean_avg_regret_gp_full + std_avg_regret_gp_full, color='blue', alpha=0.2)
    plt.plot(mean_avg_regret_rfm, label='RFM ', color='red', linewidth=3.5)
    plt.fill_between(range(budget), mean_avg_regret_rfm - std_avg_regret_rfm, mean_avg_regret_rfm + std_avg_regret_rfm, color='red', alpha=0.2)
    plt.plot(mean_avg_regret_rfm_ARD, label='RFM ARD', color='green', linewidth=3.5)
    plt.fill_between(range(budget), mean_avg_regret_rfm_ARD - std_avg_regret_rfm_ARD, mean_avg_regret_rfm_ARD + std_avg_regret_rfm_ARD, color='green', alpha=0.2)
    plt.plot(mean_avg_regret_rfm_ARD_each_it, label='RFM ARD each it', color='peru', linewidth=3.5)
    plt.fill_between(range(budget), mean_avg_regret_rfm_ARD_each_it - std_avg_regret_rfm_ARD_each_it, mean_avg_regret_rfm_ARD_each_it + std_avg_regret_rfm_ARD_each_it, color='peru', alpha=0.2)
    plt.xlabel('Iteration', fontsize=14, fontweight='bold')
    plt.ylabel('Average Regret', fontsize=14, fontweight='bold')
    plt.title(f'Average Regret over Iterations, D={d}, kernel={kernel_type}', fontsize=16, fontweight='bold')
    plt.grid(True, which="both", ls="--", linewidth=0.5)
    plt.legend()
    # make the x and y axis bold
    plt.xticks(fontweight='bold')
    plt.yticks(fontweight='bold')
    plt.savefig(fr'src\Fig\BO\Post_20_it_FULL_colville_norm\d{d}_colville_{kernel_type}\avg_regret.png')
    # save_path = os.path.join(folder, "avg_regret.png")
    # plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()

    plt.figure(figsize=(12, 8))
    plt.plot(mean_min_regret_gp, label='GP', color='violet', linewidth=3.5)
    plt.fill_between(range(budget), mean_min_regret_gp - std_min_regret_gp, mean_min_regret_gp + std_min_regret_gp, color='violet', alpha=0.2)
    if bool_full:
        plt.plot(mean_min_regret_gp_full, label='GP Full', color='blue', linewidth=3.5)
        plt.fill_between(range(budget), mean_min_regret_gp_full - std_min_regret_gp_full, mean_min_regret_gp_full + std_min_regret_gp_full, color='blue', alpha=0.2)
    plt.plot(mean_min_regret_rfm, label='RFM ', color='red', linewidth=3.5)
    plt.fill_between(range(budget), mean_min_regret_rfm - std_min_regret_rfm, mean_min_regret_rfm + std_min_regret_rfm, color='red', alpha=0.2)
    plt.plot(mean_min_regret_rfm_ARD, label='RFM ARD', color='green', linewidth=3.5)
    plt.fill_between(range(budget), mean_min_regret_rfm_ARD - std_min_regret_rfm_ARD, mean_min_regret_rfm_ARD + std_min_regret_rfm_ARD, color='green', alpha=0.2)
    plt.plot(mean_min_regret_rfm_ARD_each_it, label='RFM ARD each it', color='peru', linewidth=3.5)
    plt.fill_between(range(budget), mean_min_regret_rfm_ARD_each_it - std_min_regret_rfm_ARD_each_it, mean_min_regret_rfm_ARD_each_it + std_min_regret_rfm_ARD_each_it, color='peru', alpha=0.2)
    plt.xlabel('Iteration', fontsize=14, fontweight='bold')
    plt.ylabel('Min regret', fontsize=14, fontweight='bold')
    plt.title(f'Minimum Regret over Iterations D={d}, kernel={kernel_type}', fontsize=16, fontweight='bold')
    # plt.ylim([0,7])
    plt.grid(True, which="both", ls="--", linewidth=0.5)
    plt.legend()
    # make the x and y axis bold
    plt.xticks(fontweight='bold')
    plt.yticks(fontweight='bold')
    plt.yscale('log')
    plt.savefig(fr'C:\MSc\BO_AGOP\src\Fig\BO\Post_20_it_FULL_colville_norm\d{d}_colville_{kernel_type}\min_regret.png')
    # save_path = os.path.join(folder, "min_regret.png")
    # plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
