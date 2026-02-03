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

# list_seed = [0,1,2]
list_seed = [0,1,2,3,4]
list_dim = [4,10,20,30,50]
# list_dim = [30,50]#,30,50]
budget = 500
b =  2 # bounds

bool_Laplacian = False  # True for Laplacian kernel, False for Matern kernel

bool_full = False
bool_matern_anisotropic = True  # True for anisotropic Matern, False for isotropic Matern

if bool_Laplacian:
    kernel_type = 'MahalanobisLaplace'
else:
    kernel_type = 'Matern'
print(f"Kernel type: {kernel_type}")


for d in list_dim:    
    folder = os.path.join(
        repo_root,
        "src", "Fig", "BO", "Post_20_it_colville_norm_UCB",
        f"d{d}_colville_{kernel_type}"
    )
    # os.makedirs(folder, exist_ok=True) 
    
    os.makedirs(fr'src\Fig\BO\Post_20_it_colville_norm_UCB\d{d}_colville_{kernel_type}', exist_ok=True)
    bounds = torch.stack([torch.full((d,), -b), torch.full((d,), b)]).to(torch.double)
    # all_idx = set(range(d))

    y_compute_gp = torch.tensor([], device=device, dtype=dtype); acq_trend_gp = [];  regret_gp = []
    y_compute_gp_full = torch.tensor([], device=device, dtype=dtype); acq_trend_gp_full = []; regret_gp_full = []
    y_compute_rfm = torch.tensor([], device=device, dtype=dtype); acq_trend_rfm = []; regret_rfm = []
    y_compute_rfm_ARD = torch.tensor([], device=device, dtype=dtype); acq_trend_rfm_ARD = []; regret_rfm_ARD = []
    y_compute_rfm_ARD_each_it = torch.tensor([], device=device, dtype=dtype); acq_trend_rfm_ARD_each_it = []; regret_rfm_ARD_each_it = []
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

        for i in trange(budget, desc=f"GP dim {d} seed {seed}"):
            # normalize the data
            if train_Y.shape[0] > 5:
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

            # Train Cost Model
            # lei = LogExpectedImprovement(gp_, best_f=torch.max(train_Y_norm), maximize=True)
            lei = UpperConfidenceBound(gp_, beta=1.0, maximize=True)
            new_x, acq_value = optimize_acqf(
                acq_function=lei,
                bounds=bounds,
                q=1,
                num_restarts=1,
                raw_samples=1,
            )

            acq_trend_gp.append(acq_value.item())
            new_x = new_x.detach().to(device=device, dtype=dtype)
            # Get objective value and cost
            _, new_y = colville_neg(n=1, d=d, seed=seed, Xtr=new_x.cpu().numpy()); new_y = torch.tensor(new_y, device=device, dtype=dtype).unsqueeze(-1)

            # update training points
            train_X = torch.cat([train_X, new_x])
            train_Y = torch.cat([train_Y, new_y])
            y_seed.append(new_y.squeeze())

        y_compute_gp = torch.cat([y_compute_gp, torch.stack(y_seed)])

        print(f"Max true value of GP dim {d} seed {seed}: ", float(train_Y.max().item()))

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
                # lei = LogExpectedImprovement(gp_full, best_f=torch.max(train_Y_norm), maximize=True)
                lei = UpperConfidenceBound(gp_full, beta=1.0, maximize=True)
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

        train_X = torch.tensor([], device=device, dtype=dtype); train_X = torch.cat([train_X, first_X])
        train_Y = torch.tensor([], device=device, dtype=dtype); train_Y = torch.cat([train_Y, first_Y])
        yscaler = TorchStandardScaler()
        y_seed = []

        for i in trange(budget, desc=f"RFM dim {d} seed {seed}"):
            # normalize the data
            if train_Y.shape[0] > 5:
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

            # Train Cost Model
            # lei = LogExpectedImprovement(gp_rfm_, best_f=torch.max(train_Y_norm), maximize=True)
            lei = UpperConfidenceBound(gp_rfm_, beta=1.0, maximize=True)
            new_x, acq_value = optimize_acqf(
                acq_function=lei,
                bounds=bounds,
                q=1,
                num_restarts=1,
                raw_samples=1,
            )

            acq_trend_rfm.append(acq_value.item())
            new_x = new_x.detach().to(device=device, dtype=dtype)
            # Get objective value and cost
            _, new_y = colville_neg(n=1, d=d, seed=seed, Xtr=new_x.cpu().numpy()); new_y = torch.tensor(new_y, device=device, dtype=dtype).unsqueeze(-1)

            # update training points
            train_X = torch.cat([train_X, new_x])
            train_Y = torch.cat([train_Y, new_y])
            y_seed.append(new_y.squeeze())
        y_compute_rfm = torch.cat([y_compute_rfm, torch.stack(y_seed)])

        print(f"Max true value of RFM dim {d} seed {seed}: ", float(train_Y.max().item()))

        train_X = torch.tensor([], device=device, dtype=dtype); train_X = torch.cat([train_X, first_X])
        train_Y = torch.tensor([], device=device, dtype=dtype); train_Y = torch.cat([train_Y, first_Y])
        yscaler = TorchStandardScaler()
        y_seed = []

        for i in trange(budget, desc=f"RFM ARD dim {d} seed {seed}"):
            # normalize the data
            if train_Y.shape[0] > 5:
                train_Y_norm = yscaler.fit_transform(train_Y)
            else:
                train_Y_norm = train_Y
            train_X_np = train_X.to(device='cpu').numpy(); train_Y_np = train_Y_norm.to(device='cpu').numpy()
            if i % 20 == 0 or i == 0:
                rfm_model_ARD = RFM(
                    X_train=train_X_np, y_train=train_Y_np.flatten(), T=3, gamma=1.0, eps=1e-3, lam=1e-3, ARD=True, each_iter=False, kernel_type=kernel_type
                )

                rfm_model_ARD.fit(trace_norm=True)

                gp_rfm_ard, likelihood_rfm_ard = get_gpy_model(
                    Xtr=train_X, ytr=train_Y_norm.flatten(), gamma_=rfm_model_ARD.gamma, var_=1.0, no_noise=True, M_=rfm_model_ARD.M_rfm, kernel_type=kernel_type, trace_norm=True
                )

                covar_module = copy.deepcopy(gp_rfm_ard.covar_module)
                mean_module  = copy.deepcopy(gp_rfm_ard.mean_module)

            gp_rfm_ard = SingleTaskGP(
                train_X=train_X.double(),
                train_Y=train_Y_norm.double(),
                covar_module=covar_module,
                mean_module=mean_module,
            )
            gp_rfm_ard.likelihood = copy.deepcopy(likelihood_rfm_ard)
            gp_rfm_ard.eval(); gp_rfm_ard.likelihood.eval()
            # Train Cost Model
            # lei = LogExpectedImprovement(gp_rfm_ard, best_f=torch.max(train_Y_norm), maximize=True)
            lei = UpperConfidenceBound(gp_rfm_ard, beta=1.0, maximize=True)
            new_x, acq_value = optimize_acqf(
                acq_function=lei,
                bounds=bounds,
                q=1,
                num_restarts=1,
                raw_samples=1,
            )

            acq_trend_rfm_ARD.append(acq_value.item())
            new_x = new_x.detach().to(device=device, dtype=dtype)
            # Get objective value and cost
            _, new_y = colville_neg(n=1, d=d, seed=seed, Xtr=new_x.cpu().numpy()); new_y = torch.tensor(new_y, device=device, dtype=dtype).unsqueeze(-1)

            # update training points
            train_X = torch.cat([train_X, new_x])
            train_Y = torch.cat([train_Y, new_y])
            y_seed.append(new_y.squeeze())
        y_compute_rfm_ARD = torch.cat([y_compute_rfm_ARD, torch.stack(y_seed)])

        print(f"Max true value of RFM ARD dim {d} seed {seed}: ", float(train_Y.max().item()))

        train_X = torch.tensor([], device=device, dtype=dtype); train_X = torch.cat([train_X, first_X])
        train_Y = torch.tensor([], device=device, dtype=dtype); train_Y = torch.cat([train_Y, first_Y])
        yscaler = TorchStandardScaler()
        y_seed = []

        for i in trange(budget, desc=f"RFM ARD each it dim {d} seed {seed}"):
            # normalize the data
            if train_Y.shape[0] > 5:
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
                    Xtr=train_X, ytr=train_Y_norm.flatten(), gamma_=rfm_model_ARD_each_it.gamma, var_=1.0, no_noise=True, M_=rfm_model_ARD_each_it.M_rfm, kernel_type=kernel_type, trace_norm=True
                )

                covar_module = copy.deepcopy(gp_rfm_ard_each_it.covar_module)
                mean_module  = copy.deepcopy(gp_rfm_ard_each_it.mean_module)

            gp_rfm_ard_each_it = SingleTaskGP(
                train_X=train_X.double(),
                train_Y=train_Y_norm.double(),
                covar_module=covar_module,
                mean_module=mean_module,
            )
            gp_rfm_ard_each_it.likelihood = copy.deepcopy(likelihood_rfm_ard_each_it)
            gp_rfm_ard_each_it.eval(); gp_rfm_ard_each_it.likelihood.eval()
            # Train Cost Model
            # lei = LogExpectedImprovement(gp_rfm_ard_each_it, best_f=torch.max(train_Y_norm), maximize=True)
            lei = UpperConfidenceBound(gp_rfm_ard_each_it, beta=1.0, maximize=True)
            new_x, acq_value = optimize_acqf(
                acq_function=lei,
                bounds=bounds,
                q=1,
                num_restarts=1,
                raw_samples=1,
            )

            acq_trend_rfm_ARD_each_it.append(acq_value.item())
            new_x = new_x.detach().to(device=device, dtype=dtype)
            # Get objective value and cost
            _, new_y = colville_neg(n=1, d=d, seed=seed, Xtr=new_x.cpu().numpy()); new_y = torch.tensor(new_y, device=device, dtype=dtype).unsqueeze(-1)

            # update training points
            train_X = torch.cat([train_X, new_x])
            train_Y = torch.cat([train_Y, new_y])
            y_seed.append(new_y.squeeze())

        y_compute_rfm_ARD_each_it = torch.cat([y_compute_rfm_ARD_each_it, torch.stack(y_seed)])

        print(f"Max true value of RFM ARD each it dim {d} seed {seed}: ", float(train_Y.max().item()))

        # the max value of the colville negative function is at (1,...,1), which is 0
        _,tmp_max_colville_neg = colville_neg(n=1, d=d, seed=seed, Xtr=np.ones((1,d)))

        max_colville_neg = torch.cat([max_colville_neg, torch.tensor([tmp_max_colville_neg.item()], device=device, dtype=dtype)])
        print(f"Max value of negative Colville dim {d} seed {seed}: ", float(tmp_max_colville_neg))

        # if bool_Laplacian and bool_full:
        #     seed_regret_gp_full = max_colville_neg - y_compute_gp_full #regret_gp_full.extend(seed_regret_gp_full.tolist())

    regret_gp = torch.tensor([], device=device, dtype=dtype); regret_rfm = torch.tensor([], device=device, dtype=dtype); regret_rfm_ARD = torch.tensor([], device=device, dtype=dtype); regret_rfm_ARD_each_it = torch.tensor([], device=device, dtype=dtype)
    y_compute_gp = y_compute_gp.reshape(len(list_seed), budget); y_compute_rfm = y_compute_rfm.reshape(len(list_seed), budget); y_compute_rfm_ARD = y_compute_rfm_ARD.reshape(len(list_seed), budget); y_compute_rfm_ARD_each_it = y_compute_rfm_ARD_each_it.reshape(len(list_seed), budget)
    for se in range(len(list_seed)):
        seed_regret_gp = max_colville_neg[se] - y_compute_gp[se]; seed_regret_rfm = max_colville_neg[se] - y_compute_rfm[se]; seed_regret_rfm_ARD = max_colville_neg[se] - y_compute_rfm_ARD[se]; seed_regret_rfm_ARD_each_it = max_colville_neg[se] - y_compute_rfm_ARD_each_it[se]
        regret_gp = torch.cat([regret_gp, seed_regret_gp]); regret_rfm = torch.cat([regret_rfm, seed_regret_rfm]); regret_rfm_ARD = torch.cat([regret_rfm_ARD, seed_regret_rfm_ARD]); regret_rfm_ARD_each_it = torch.cat([regret_rfm_ARD_each_it, seed_regret_rfm_ARD_each_it])

    regret_gp = np.array(regret_gp.cpu()).reshape(len(list_seed), budget); regret_rfm = np.array(regret_rfm.cpu()).reshape(len(list_seed), budget); regret_rfm_ARD = np.array(regret_rfm_ARD.cpu()).reshape(len(list_seed), budget); regret_rfm_ARD_each_it = np.array(regret_rfm_ARD_each_it.cpu()).reshape(len(list_seed), budget)

    if bool_Laplacian and bool_full:
        y_compute_gp_full = y_compute_gp_full.reshape(len(list_seed), budget)
        regret_gp_full = torch.tensor([], device=device, dtype=dtype)
        for se in range(len(list_seed)):
            seed_regret_gp_full = max_colville_neg[se] - y_compute_gp_full[se]
            regret_gp_full = torch.cat([regret_gp_full, seed_regret_gp_full])

        regret_gp_full = np.array(regret_gp_full.cpu()).reshape(len(list_seed), budget)

    if bool_Laplacian and bool_full:
        n_data={
            'budget': budget,
            'dimension': d,
            'regret_gp': regret_gp,
            'regret_gp_full': regret_gp_full,
            'regret_rfm': regret_rfm,
            'regret_rfm_ARD': regret_rfm_ARD,
            'regret_rfm_ARD_each_it': regret_rfm_ARD_each_it,
            'acq_trend_gp': acq_trend_gp,
            'acq_trend_gp_full': acq_trend_gp_full,
            'acq_trend_rfm': acq_trend_rfm,
            'acq_trend_rfm_ARD': acq_trend_rfm_ARD,
            'acq_trend_rfm_ARD_each_it': acq_trend_rfm_ARD_each_it,
            'y_compute_gp': y_compute_gp.cpu(),
            'y_compute_gp_full': y_compute_gp_full.cpu(),
            'y_compute_rfm': y_compute_rfm.cpu(),
            'y_compute_rfm_ARD': y_compute_rfm_ARD.cpu(),
            'y_compute_rfm_ARD_each_it': y_compute_rfm_ARD_each_it.cpu(),
        }
    elif bool_Laplacian and not bool_full:
        n_data={
            'budget': budget,
            'dimension': d,
            'regret_gp': regret_gp,
            'regret_rfm': regret_rfm,
            'regret_rfm_ARD': regret_rfm_ARD,
            'regret_rfm_ARD_each_it': regret_rfm_ARD_each_it,
            'acq_trend_gp': acq_trend_gp,
            'acq_trend_rfm': acq_trend_rfm,
            'acq_trend_rfm_ARD': acq_trend_rfm_ARD,
            'acq_trend_rfm_ARD_each_it': acq_trend_rfm_ARD_each_it,
            'y_compute_gp': y_compute_gp.cpu(),
            'y_compute_rfm': y_compute_rfm.cpu(),
            'y_compute_rfm_ARD': y_compute_rfm_ARD.cpu(),
            'y_compute_rfm_ARD_each_it': y_compute_rfm_ARD_each_it.cpu(),
        }

    elif not bool_Laplacian:
        n_data={
            'budget': budget,
            'dimension': d,
            'regret_gp': regret_gp,
            'regret_rfm': regret_rfm,
            'regret_rfm_ARD': regret_rfm_ARD,
            'regret_rfm_ARD_each_it': regret_rfm_ARD_each_it,
            'acq_trend_gp': acq_trend_gp,
            'acq_trend_rfm': acq_trend_rfm,
            'acq_trend_rfm_ARD': acq_trend_rfm_ARD,
            'acq_trend_rfm_ARD_each_it': acq_trend_rfm_ARD_each_it,
            'y_compute_gp': y_compute_gp.cpu(),
            'y_compute_rfm': y_compute_rfm.cpu(),
            'y_compute_rfm_ARD': y_compute_rfm_ARD.cpu(),
            'y_compute_rfm_ARD_each_it': y_compute_rfm_ARD_each_it.cpu(),
        }
    else:
        n_data={
            'budget': budget,
            'dimension': d,
            'regret_gp': regret_gp,
            'regret_rfm': regret_rfm,
            'regret_rfm_ARD': regret_rfm_ARD,
            'regret_rfm_ARD_each_it': regret_rfm_ARD_each_it,
            'acq_trend_gp': acq_trend_gp,
            'acq_trend_rfm': acq_trend_rfm,
            'acq_trend_rfm_ARD': acq_trend_rfm_ARD,
            'acq_trend_rfm_ARD_each_it': acq_trend_rfm_ARD_each_it,
            'y_compute_gp': y_compute_gp.cpu(),
            'y_compute_rfm': y_compute_rfm.cpu(),
            'y_compute_rfm_ARD': y_compute_rfm_ARD.cpu(),
            'y_compute_rfm_ARD_each_it': y_compute_rfm_ARD_each_it.cpu(),
        }

    data_dir = os.path.join("src", "BO", "Data","Post_20_it_colville_norm_UCB")
    os.makedirs(data_dir, exist_ok=True)
    filename = f"BO_data_d{d}_colville_{kernel_type}.pt"
    save_path = os.path.join(data_dir, filename)

    torch.save(n_data, save_path)

    list_avg_regret_gp = []; list_avg_regret_gp_full = []; list_avg_regret_rfm = []; list_avg_regret_rfm_ARD = []; list_avg_regret_rfm_ARD_each_it = []
    list_min_regret_gp = []; list_min_regret_gp_full = []; list_min_regret_rfm = []; list_min_regret_rfm_ARD = []; list_min_regret_rfm_ARD_each_it = []
    if bool_full:
        list_min_regret_gp_full = []; list_avg_regret_gp_full = []

    # create a list (budget,len(list_seed)) for avg regret at each iteration, and min regret at each iteration
    # for s in range(len(list_seed)):
    for it in range(budget):
        avg_regret_gp = np.mean(regret_gp[:, :it+1], axis=1); avg_regret_rfm = np.mean(regret_rfm[:, :it+1], axis=1); avg_regret_rfm_ARD = np.mean(regret_rfm_ARD[:, :it+1], axis=1); avg_regret_rfm_ARD_each_it = np.mean(regret_rfm_ARD_each_it[:, :it+1], axis=1)
        list_avg_regret_gp.append(avg_regret_gp); list_avg_regret_rfm.append(avg_regret_rfm); list_avg_regret_rfm_ARD.append(avg_regret_rfm_ARD); list_avg_regret_rfm_ARD_each_it.append(avg_regret_rfm_ARD_each_it)
        min_regret_gp = np.min(regret_gp[:, :it+1], axis=1); min_regret_rfm = np.min(regret_rfm[:, :it+1], axis=1); min_regret_rfm_ARD = np.min(regret_rfm_ARD[:, :it+1], axis=1); min_regret_rfm_ARD_each_it = np.min(regret_rfm_ARD_each_it[:, :it+1], axis=1)
        list_min_regret_gp.append(min_regret_gp); list_min_regret_rfm.append(min_regret_rfm); list_min_regret_rfm_ARD.append(min_regret_rfm_ARD); list_min_regret_rfm_ARD_each_it.append(min_regret_rfm_ARD_each_it)
        if bool_full:
            avg_regret_gp_full = np.mean(regret_gp_full[:, :it+1], axis=1)
            list_avg_regret_gp_full.append(avg_regret_gp_full)
            min_regret_gp_full = np.min(regret_gp_full[:, :it+1], axis=1)
            list_min_regret_gp_full.append(min_regret_gp_full)

    # mean and std over seeds
    mean_avg_regret_gp = np.mean(np.array(list_avg_regret_gp), axis=1); std_avg_regret_gp = np.std(np.array(list_avg_regret_gp), axis=1)
    mean_avg_regret_rfm = np.mean(np.array(list_avg_regret_rfm), axis=1); std_avg_regret_rfm = np.std(np.array(list_avg_regret_rfm), axis=1)
    mean_avg_regret_rfm_ARD = np.mean(np.array(list_avg_regret_rfm_ARD), axis=1); std_avg_regret_rfm_ARD = np.std(np.array(list_avg_regret_rfm_ARD), axis=1)
    mean_avg_regret_rfm_ARD_each_it = np.mean(np.array(list_avg_regret_rfm_ARD_each_it), axis=1); std_avg_regret_rfm_ARD_each_it = np.std(np.array(list_avg_regret_rfm_ARD_each_it), axis=1)
    mean_min_regret_gp = np.mean(np.array(list_min_regret_gp), axis=1); std_min_regret_gp = np.std(np.array(list_min_regret_gp), axis=1)
    mean_min_regret_rfm = np.mean(np.array(list_min_regret_rfm), axis=1); std_min_regret_rfm = np.std(np.array(list_min_regret_rfm), axis=1)
    mean_min_regret_rfm_ARD = np.mean(np.array(list_min_regret_rfm_ARD), axis=1); std_min_regret_rfm_ARD = np.std(np.array(list_min_regret_rfm_ARD), axis=1)
    mean_min_regret_rfm_ARD_each_it = np.mean(np.array(list_min_regret_rfm_ARD_each_it), axis=1); std_min_regret_rfm_ARD_each_it = np.std(np.array(list_min_regret_rfm_ARD_each_it), axis=1)
    if bool_full:
        mean_avg_regret_gp_full = np.mean(np.array(list_avg_regret_gp_full), axis=1); std_avg_regret_gp_full = np.std(np.array(list_avg_regret_gp_full), axis=1)
        mean_min_regret_gp_full = np.mean(np.array(list_min_regret_gp_full), axis=1); std_min_regret_gp_full = np.std(np.array(list_min_regret_gp_full), axis=1)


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
    plt.savefig(fr'src\Fig\BO\Post_20_it_colville_norm_UCB\d{d}_colville_{kernel_type}\avg_regret.png')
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
    plt.savefig(fr'C:\MSc\BO_AGOP\src\Fig\BO\Post_20_it_colville_norm_UCB\d{d}_colville_{kernel_type}\min_regret.png')
    # save_path = os.path.join(folder, "min_regret.png")
    # plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
