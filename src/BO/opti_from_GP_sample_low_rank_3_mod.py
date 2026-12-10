# in this script we just use the GP and RFM models

from utils import GPOracle, RFM, train_gp, get_gpy_model, TorchStandardScaler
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

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
dtype = torch.float32
repo_root = "/content/drive/MyDrive/MSc/BO_AGOP"

list_seed = [0,1,2,3,4]
# list_dim = [75]#,30,50]
list_dim = [10,30,50]#,30,50]
budget = 500
b =  1

d_use = 5

bool_Laplacian = True  # True for Laplacian kernel, False for Matern kernel
bool_squared = False
bool_matern_anisotropic = True  # True for anisotropic Matern, False for isotropic Matern

if bool_Laplacian:
    kernel_type = 'MahalanobisLaplace'
    if bool_squared:
        kernel_type = 'LaplaceSquared'
else:
    kernel_type = 'Matern'
print(f"Kernel type: {kernel_type}")


for d in list_dim:

    # folder = os.path.join(
    #     repo_root, 
    #     "src", "Fig", "BO","Post_20_it_norm_low_rank_3_models",
    #     f"d{d}_rank_{d_use}_{kernel_type}"
    # )
    # os.makedirs(folder, exist_ok=True) 
    
    os.makedirs(fr'src\Fig\BO\Post_20_it_norm_low_rank_3_models\d{d}_rank_{d_use}_{kernel_type}', exist_ok=True)

    raw_samples  = min(2048, 64 * d)   # d=10->640, d=30->1920, d=50->2048
    num_restarts = min(40, 10 + d // 2)  # d=10->15, d=30->25, d=50->35

    bounds = torch.stack([torch.full((d,), -b), torch.full((d,), b)]).to(torch.double)
    # all_idx = set(range(d))

    y_compute_gp = torch.tensor([], device=device, dtype=dtype); acq_trend_gp = [];  regret_gp = []
    y_compute_rfm = torch.tensor([], device=device, dtype=dtype); acq_trend_rfm = []; regret_rfm = []
    y_compute_rfm_ARD_each_it = torch.tensor([], device=device, dtype=dtype); acq_trend_rfm_ARD_each_it = []; regret_rfm_ARD_each_it = []
    
    true_idx_all = []
    match_rfm =[];  match_gp =[]; match_rfm_ARD_each_it =[]
    it_found_rfm =[]; it_found_gp =[]; it_found_rfm_ARD_each_it =[]
    max_gp_oracle = torch.tensor([], device=device, dtype=dtype)

    for seed in list_seed:
        torch.manual_seed(seed); np.random.seed(seed)
        # if forcing_zeros:
        div = d - d_use
        # create a list with int(div) unique random integers between 0 and d-1 using torch
        generator = torch.Generator(device='cpu').manual_seed(seed)
        random_indices = torch.randperm(d, generator=generator)[:int(div)].tolist()
        print(f"random indices: {random_indices}, in total {len(random_indices)}") 
        # else:
        #     random_indices = None

        generator = torch.Generator(device=device).manual_seed(seed)
        GP_oracle = GPOracle(X_prior=None, y_prior=None, g_oracle=generator, d=d, device=device, dtype=dtype, force_zeros=None, kernel=kernel_type, low_rank=random_indices)
        first_X = copy.deepcopy(GP_oracle.X_prior).to(device)
        first_Y = copy.deepcopy(GP_oracle.y_prior).to(device)
        true_M = GP_oracle.M

        train_X = torch.tensor([], device=device, dtype=dtype); train_X = torch.cat([train_X, first_X])
        train_Y = torch.tensor([], device=device, dtype=dtype); train_Y = torch.cat([train_Y, first_Y])
        y_seed = []
        yscaler = TorchStandardScaler()

        for i in trange(budget, desc=f"GP dim {d} seed {seed}"):
            # normalize the data
            if train_Y.shape[0] > 100:
                train_Y_norm = yscaler.fit_transform(train_Y)
            else:
                train_Y_norm = train_Y

            if i % 20 == 0 or i == 0:
                model_gp, likelihood_gp, K_gp, _, M_gp, gamma_gp, _, _, _, _, _ = train_gp(
                    T=250, X_train=train_X.to(dtype=dtype), y_train=train_Y_norm.to(dtype=dtype), X_test=None, y_test=None, full_metric=False, kernel_type=kernel_type, anisotropic=bool_matern_anisotropic
                )

                covar_module = copy.deepcopy(model_gp.covar_module)
                mean_module  = copy.deepcopy(model_gp.mean_module)

            gp_ = SingleTaskGP(
                train_X=train_X.double(),
                train_Y=train_Y_norm.double(),
                covar_module=covar_module,
                mean_module=mean_module,
            )
            
            gp_.likelihood = copy.deepcopy(likelihood_gp)
            gp_.eval(); gp_.likelihood.eval()

            # mll = ExactMarginalLogLikelihood(likelihood=gp_.likelihood, model=gp_)
            # fit_gpytorch_mll(mll)

            # Train Cost Model
            lei = LogExpectedImprovement(gp_, best_f=torch.max(train_Y_norm), maximize=True)
            # lei = UpperConfidenceBound(gp_, beta=1.0, maximize=True)
            new_x, acq_value = optimize_acqf(
                acq_function=lei,
                bounds=bounds,
                q=1,
                num_restarts=num_restarts,
                raw_samples=raw_samples,
                options = {"maxiter": 40}
            )
            
            acq_trend_gp.append(acq_value.item())
            new_x = new_x.detach().to(device=device, dtype=dtype)
            # Get objective value and cost
            new_y = GP_oracle.add_point(new_x)

            # update training points
            train_X = torch.cat([train_X, new_x])
            train_Y = torch.cat([train_Y, new_y])
            y_seed.append(new_y.detach().squeeze())

        y_compute_gp = torch.cat([y_compute_gp, torch.stack(y_seed)])
        print(f"Max true value of GP dim {d} seed {seed}: ", float(torch.stack(y_seed).max().item()))

        train_X = torch.tensor([], device=device, dtype=dtype); train_X = torch.cat([train_X, first_X])
        train_Y = torch.tensor([], device=device, dtype=dtype); train_Y = torch.cat([train_Y, first_Y])
        y_seed = []
        yscaler = TorchStandardScaler()

        for i in trange(budget, desc=f"RFM dim {d} seed {seed}"):
            # normalize the data
            if train_Y.shape[0] > 100:
                train_Y_norm = yscaler.fit_transform(train_Y)
            else:
                train_Y_norm = train_Y

            train_X_np = train_X.to(device='cpu').numpy(); train_Y_np = train_Y_norm.to(device='cpu').numpy()    
            if i % 20 == 0 or i == 0:
                rfm_model = RFM(
                    X_train=train_X_np, y_train=train_Y_np.flatten(), T=3, gamma=1.0, eps=1e-3, lam=1e-3, ARD=False, kernel_type=kernel_type
                )
                rfm_model.fit(trace_norm=True)

                gp_rfm, likelihood_rfm = get_gpy_model(
                    Xtr=train_X, ytr=train_Y_norm.flatten(), gamma_=rfm_model.gamma, var_=1.0, no_noise=False, M_=rfm_model.M_rfm, kernel_type=kernel_type
                )

                covar_module = copy.deepcopy(gp_rfm.covar_module)
                mean_module  = copy.deepcopy(gp_rfm.mean_module)

            gp_rfm_ = SingleTaskGP(
                train_X=train_X.double(),
                train_Y=train_Y_norm.double(),
                covar_module=covar_module,
                mean_module=mean_module,
            )
            gp_rfm_.likelihood = copy.deepcopy(likelihood_rfm)
            gp_rfm_.eval(); gp_rfm_.likelihood.eval()
            # mll = ExactMarginalLogLikelihood(likelihood=gp_rfm_.likelihood, model=gp_rfm_)
            # fit_gpytorch_mll(mll)

            # Train Cost Model
            lei = LogExpectedImprovement(gp_rfm_, best_f=torch.max(train_Y_norm), maximize=True)
            # lei = UpperConfidenceBound(gp_rfm_, beta=1.0, maximize=True)
            new_x, acq_value = optimize_acqf(
                acq_function=lei,
                bounds=bounds,
                q=1,
                num_restarts=num_restarts,
                raw_samples=raw_samples,
                options = {"maxiter": 40}
            )

            acq_trend_rfm.append(acq_value.item())
            new_x = new_x.detach().to(device=device, dtype=dtype)
            # Get objective value and cost
            new_y = GP_oracle.add_point(new_x)

            # update training points
            train_X = torch.cat([train_X, new_x])
            train_Y = torch.cat([train_Y, new_y])
            y_seed.append(new_y.detach().squeeze())

        y_compute_rfm = torch.cat([y_compute_rfm, torch.stack(y_seed)])

        print(f"Max true value of RFM dim {d} seed {seed}: ", float(torch.stack(y_seed).max().item()))
        
        train_X = torch.tensor([], device=device, dtype=dtype); train_X = torch.cat([train_X, first_X])
        train_Y = torch.tensor([], device=device, dtype=dtype); train_Y = torch.cat([train_Y, first_Y])
        y_seed = []
        yscaler = TorchStandardScaler()

        for i in trange(budget, desc=f"RFM ARD each it dim {d} seed {seed}"):
            # normalize the data
            if train_Y.shape[0] > 100:
                train_Y_norm = yscaler.fit_transform(train_Y)
            else:
                train_Y_norm = train_Y
            train_X_np = train_X.to(device='cpu').numpy(); train_Y_np = train_Y_norm.to(device='cpu').numpy()    

            if i % 20 == 0 or i == 0:
                rfm_model_ARD_each_it = RFM(
                    X_train=train_X_np, y_train=train_Y_np.flatten(), T=3, gamma=1.0, eps=1e-3, lam=1e-3, ARD=True, each_iter=True, kernel_type=kernel_type
                )

                rfm_model_ARD_each_it.fit(trace_norm=True)
                
                gp_rfm_ard_each_it, likelihood_rfm_ard_each_it = get_gpy_model(
                    Xtr=train_X, ytr=train_Y_norm.flatten(), gamma_=rfm_model_ARD_each_it.gamma, var_=float(rfm_model_ARD_each_it.output_scale), no_noise=True, M_=rfm_model_ARD_each_it.M_rfm, kernel_type=kernel_type, trace_norm=True
                )

                covar_module = copy.deepcopy(gp_rfm_ard_each_it.covar_module)
                mean_module  = copy.deepcopy(gp_rfm_ard_each_it.mean_module)

            gp_rfm_ard_each_it_ = SingleTaskGP(
                train_X=train_X.double(),
                train_Y=train_Y_norm.double(),
                covar_module=covar_module,
                mean_module=mean_module,
            )
            gp_rfm_ard_each_it_.likelihood = copy.deepcopy(likelihood_rfm_ard_each_it)
            gp_rfm_ard_each_it_.eval(); gp_rfm_ard_each_it_.likelihood.eval()

            # Train Cost Model
            lei = LogExpectedImprovement(gp_rfm_ard_each_it_, best_f=torch.max(train_Y_norm), maximize=True)
            # lei = UpperConfidenceBound(gp_rfm_ard_each_it_, beta=1.0, maximize=True)
            new_x, acq_value = optimize_acqf(
                acq_function=lei,
                bounds=bounds,
                q=1,
                num_restarts=num_restarts,
                raw_samples=raw_samples,
                options = {"maxiter": 40}
            )
            
            acq_trend_rfm_ARD_each_it.append(acq_value.item())
            new_x = new_x.detach().to(device=device, dtype=dtype)
            # Get objective value and cost
            new_y = GP_oracle.add_point(new_x)

            # update training points
            train_X = torch.cat([train_X, new_x])
            train_Y = torch.cat([train_Y, new_y])
            y_seed.append(new_y.detach().squeeze())

        y_compute_rfm_ARD_each_it = torch.cat([y_compute_rfm_ARD_each_it, torch.stack(y_seed)])
        print(f"Max true value of RFM ARD each it dim {d} seed {seed}: ", float(torch.stack(y_seed).max().item()))

        
        # all_idx = set(range(d))
        # if forcing_zeros:
        true_idx = [i for i in range(d) if i not in random_indices]
        # else:
        #     true_idx = list(range(d))
        tmp_max_gp_oracle = GP_oracle.get_regret(max=True, n_grid=5000, true_idx=true_idx)

        max_gp_oracle = torch.cat([max_gp_oracle, torch.tensor([tmp_max_gp_oracle], device=device, dtype=dtype)])



    # ensure the shape is (num_seeds, budget)
    regret_gp = torch.tensor([], device=device, dtype=dtype); regret_rfm = torch.tensor([], device=device, dtype=dtype); regret_rfm_ARD_each_it = torch.tensor([], device=device, dtype=dtype)
    y_compute_gp = y_compute_gp.reshape(len(list_seed), budget); y_compute_rfm = y_compute_rfm.reshape(len(list_seed), budget); y_compute_rfm_ARD_each_it = y_compute_rfm_ARD_each_it.reshape(len(list_seed), budget)
    for se in range(len(list_seed)):
        seed_regret_gp = max_gp_oracle[se] - y_compute_gp[se]; seed_regret_rfm = max_gp_oracle[se] - y_compute_rfm[se]; seed_regret_rfm_ARD_each_it = max_gp_oracle[se] - y_compute_rfm_ARD_each_it[se]
        regret_gp = torch.cat([regret_gp, seed_regret_gp]); regret_rfm = torch.cat([regret_rfm, seed_regret_rfm]); regret_rfm_ARD_each_it = torch.cat([regret_rfm_ARD_each_it, seed_regret_rfm_ARD_each_it])

    regret_gp = np.array(regret_gp.cpu()).reshape(len(list_seed), budget); regret_rfm = np.array(regret_rfm.cpu()).reshape(len(list_seed), budget); regret_rfm_ARD_each_it = np.array(regret_rfm_ARD_each_it.cpu()).reshape(len(list_seed), budget)
# regret_gp = np.array(seed_regret_gp.cpu()).reshape(len(list_seed), budget); regret_rfm = np.array(seed_regret_rfm.cpu()).reshape(len(list_seed), budget); regret_rfm_ARD = np.array(seed_regret_rfm_ARD.cpu()).reshape(len(list_seed), budget); regret_rfm_ARD_each_it = np.array(seed_regret_rfm_ARD_each_it.cpu()).reshape(len(list_seed), budget)

    n_data={
        'budget': budget,
        'dimension': d,
        'regret_gp': regret_gp,
        'regret_rfm': regret_rfm,
        'regret_rfm_ARD_each_it': regret_rfm_ARD_each_it,
        'acq_trend_gp': acq_trend_gp,
        'acq_trend_rfm': acq_trend_rfm,
        'acq_trend_rfm_ARD_each_it': acq_trend_rfm_ARD_each_it,
        'true_dim_indices': true_idx,
        'y_compute_gp': y_compute_gp.cpu(),
        'y_compute_rfm': y_compute_rfm.cpu(),
        'y_compute_rfm_ARD_each_it': y_compute_rfm_ARD_each_it.cpu(),
    }

    data_dir = os.path.join("src", "BO", "Data","Post_20_it_norm_low_rank_3_models")
    os.makedirs(data_dir, exist_ok=True)
    filename = f"BO_data_d{d}_rank_{d_use}_{kernel_type}.pt"
    save_path = os.path.join(data_dir, filename)

    torch.save(n_data, save_path)

    list_avg_regret_gp = []; list_avg_regret_rfm = []; list_avg_regret_rfm_ARD_each_it = []
    list_min_regret_gp = []; list_min_regret_rfm = []; list_min_regret_rfm_ARD_each_it = []

    # create a list (budget,len(list_seed)) for avg regret at each iteration, and min regret at each iteration
    # for s in range(len(list_seed)):
    for it in range(budget):
        avg_regret_gp = np.mean(regret_gp[:, :it+1], axis=1); avg_regret_rfm = np.mean(regret_rfm[:, :it+1], axis=1); avg_regret_rfm_ARD_each_it = np.mean(regret_rfm_ARD_each_it[:, :it+1], axis=1)
        list_avg_regret_gp.append(avg_regret_gp); list_avg_regret_rfm.append(avg_regret_rfm); list_avg_regret_rfm_ARD_each_it.append(avg_regret_rfm_ARD_each_it)
        min_regret_gp = np.min(regret_gp[:, :it+1], axis=1); min_regret_rfm = np.min(regret_rfm[:, :it+1], axis=1); min_regret_rfm_ARD_each_it = np.min(regret_rfm_ARD_each_it[:, :it+1], axis=1)
        list_min_regret_gp.append(min_regret_gp); list_min_regret_rfm.append(min_regret_rfm); list_min_regret_rfm_ARD_each_it.append(min_regret_rfm_ARD_each_it)

    # mean and std over seeds
    mean_avg_regret_gp = np.mean(np.array(list_avg_regret_gp), axis=1); std_avg_regret_gp = np.std(np.array(list_avg_regret_gp), axis=1)
    mean_avg_regret_rfm = np.mean(np.array(list_avg_regret_rfm), axis=1); std_avg_regret_rfm = np.std(np.array(list_avg_regret_rfm), axis=1)
    mean_avg_regret_rfm_ARD_each_it = np.mean(np.array(list_avg_regret_rfm_ARD_each_it), axis=1); std_avg_regret_rfm_ARD_each_it = np.std(np.array(list_avg_regret_rfm_ARD_each_it), axis=1)
    mean_min_regret_gp = np.mean(np.array(list_min_regret_gp), axis=1); std_min_regret_gp = np.std(np.array(list_min_regret_gp), axis=1)
    mean_min_regret_rfm = np.mean(np.array(list_min_regret_rfm), axis=1); std_min_regret_rfm = np.std(np.array(list_min_regret_rfm), axis=1)
    mean_min_regret_rfm_ARD_each_it = np.mean(np.array(list_min_regret_rfm_ARD_each_it), axis=1); std_min_regret_rfm_ARD_each_it = np.std(np.array(list_min_regret_rfm_ARD_each_it), axis=1)

    plt.figure(figsize=(12, 8)) 
    plt.plot(mean_avg_regret_gp, label='GP', color='violet', linewidth=3.5)
    plt.fill_between(range(budget), mean_avg_regret_gp - std_avg_regret_gp, mean_avg_regret_gp + std_avg_regret_gp, color='violet', alpha=0.2)
    plt.plot(mean_avg_regret_rfm, label='RFM ', color='red', linewidth=3.5)
    plt.fill_between(range(budget), mean_avg_regret_rfm - std_avg_regret_rfm, mean_avg_regret_rfm + std_avg_regret_rfm, color='red', alpha=0.2)
    plt.plot(mean_avg_regret_rfm_ARD_each_it, label='RFM ARD Each It', color='peru', linewidth=3.5)
    plt.fill_between(range(budget), mean_avg_regret_rfm_ARD_each_it - std_avg_regret_rfm_ARD_each_it, mean_avg_regret_rfm_ARD_each_it + std_avg_regret_rfm_ARD_each_it, color='peru', alpha=0.2)
    plt.xlabel('Iteration', fontsize=14, fontweight='bold')
    plt.ylabel('Average Regret', fontsize=14, fontweight='bold')
    plt.title(f'Average Regret over Iterations, D={d} rank={d_use}, kernel={kernel_type}', fontsize=16, fontweight='bold')
    plt.grid(True, which="both", ls="--", linewidth=0.5)
    plt.legend()
    # make the x and y axis bold
    plt.xticks(fontweight='bold')
    plt.yticks(fontweight='bold')
    plt.savefig(fr'src\Fig\BO\Post_20_it_norm_low_rank_3_models\d{d}_rank_{d_use}_{kernel_type}\avg_regret.png')
    # save_path = os.path.join(folder, "avg_regret.png")
    # plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()

    plt.figure(figsize=(12, 8))
    plt.plot(mean_min_regret_gp, label='GP', color='violet', linewidth=3.5)
    plt.fill_between(range(budget), mean_min_regret_gp - std_min_regret_gp, mean_min_regret_gp + std_min_regret_gp, color='violet', alpha=0.2)
    plt.plot(mean_min_regret_rfm, label='RFM ', color='red', linewidth=3.5)
    plt.fill_between(range(budget), mean_min_regret_rfm - std_min_regret_rfm, mean_min_regret_rfm + std_min_regret_rfm, color='red', alpha=0.2)
    plt.plot(mean_min_regret_rfm_ARD_each_it, label='RFM ARD Each It', color='peru', linewidth=3.5)
    plt.fill_between(range(budget), mean_min_regret_rfm_ARD_each_it - std_min_regret_rfm_ARD_each_it, mean_min_regret_rfm_ARD_each_it + std_min_regret_rfm_ARD_each_it, color='peru', alpha=0.2)
    plt.xlabel('Iteration', fontsize=14, fontweight='bold')
    plt.ylabel('Min regret', fontsize=14, fontweight='bold')
    plt.title(f'Minimum Regret over Iterations D={d} rank={d_use}, kernel={kernel_type}', fontsize=16, fontweight='bold')
    # plt.plot(mean_min_regret_rfm_ARD_each_it, label='RFM ARD Each It', color='peru', linewidth=3.5)
    # plt.fill_between(range(budget), mean_min_regret_rfm_ARD_each_it - std_min_regret_rfm_ARD_each_it, mean_min_regret_rfm_ARD_each_it + std_min_regret_rfm_ARD_each_it, color='peru', alpha=0.2)
    # plt.ylim([0,7])
    plt.grid(True, which="both", ls="--", linewidth=0.5)
    plt.legend()
    plt.yscale('log')
    # make the x and y axis bold
    plt.xticks(fontweight='bold')
    plt.yticks(fontweight='bold')
    plt.savefig(fr'C:\MSc\BO_AGOP\src\Fig\BO\Post_20_it_norm_low_rank_3_models\d{d}_rank_{d_use}_{kernel_type}\min_regret.png')
    # save_path = os.path.join(folder, "min_regret.png")
    # plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()

    # plot the istantaneous regret 
    mean_ist_regret_gp = np.mean(regret_gp, axis=0); std_ist_regret_gp = np.std(regret_gp, axis=0)
    mean_ist_regret_rfm = np.mean(regret_rfm, axis=0); std_ist_regret_rfm = np.std(regret_rfm, axis=0)
    mean_ist_regret_rfm_ARD_each_it = np.mean(regret_rfm_ARD_each_it, axis=0); std_ist_regret_rfm_ARD_each_it = np.std(regret_rfm_ARD_each_it, axis=0)
    plt.figure(figsize=(12, 8))
    plt.plot(mean_ist_regret_gp, label='GP', color='violet', linewidth=3.5)
    plt.fill_between(range(budget), mean_ist_regret_gp - std_ist_regret_gp, mean_ist_regret_gp + std_ist_regret_gp, color='violet', alpha=0.2)
    plt.plot(mean_ist_regret_rfm, label='RFM ', color='red', linewidth=3.5)
    plt.fill_between(range(budget), mean_ist_regret_rfm - std_ist_regret_rfm, mean_ist_regret_rfm + std_ist_regret_rfm, color='red', alpha=0.2)
    plt.plot(mean_ist_regret_rfm_ARD_each_it, label='RFM ARD Each It', color='peru', linewidth=3.5)
    plt.fill_between(range(budget), mean_ist_regret_rfm_ARD_each_it - std_ist_regret_rfm_ARD_each_it, mean_ist_regret_rfm_ARD_each_it + std_ist_regret_rfm_ARD_each_it, color='peru', alpha=0.2)
    plt.xlabel('Iteration', fontsize=14, fontweight='bold') 
    plt.ylabel('Instantaneous Regret', fontsize=14, fontweight='bold')
    plt.title(f'Instantaneous Regret over Iterations D={d} rank={d_use}, kernel={kernel_type}', fontsize=16, fontweight='bold')
    plt.grid(True, which="both", ls="--", linewidth=0.5)
    plt.legend()
    plt.yscale('log')
    # make the x and y axis bold
    plt.xticks(fontweight='bold')
    plt.yticks(fontweight='bold')
    plt.savefig(fr'src\Fig\BO\Post_20_it_norm_low_rank_3_models\d{d}_rank_{d_use}_{kernel_type}\ist_regret.png')
    # save_path = os.path.join(folder, "ist_regret.png")