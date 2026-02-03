from utils import  create_synth_joint, K_mah, RFM, train_gp, get_gpy_model, toy_data, TorchStandardScaler, K_matern
import numpy as np
import matplotlib.pyplot as plt
import torch
import os
from torch.distributions import MultivariateNormal
import gpytorch
import warnings
from gpytorch.utils.warnings import GPInputWarning
warnings.filterwarnings("ignore", category=GPInputWarning)
warnings.filterwarnings(
    "ignore",
    message="optimizer contains a parameter group with duplicate parameters"
)

list_seed = [0, 1, 2, 3, 4]
T_gp = 250
# list_dim = [2,5,10,15]
list_dim = [5,10,15,20,30,50]
# list_dim = [10,15,20,30,50] # for toy data, since the function only depends on first 10 dimensions
# list_dim = [10]
list_n = [20,30,40,50,75,100,125,150,200,250,300,500,700,900,1000]
# list_n = [20,900]
test_n = 500

bool_Laplacian = True
bool_toy_data = False
bool_isotropic = True

if bool_Laplacian:
    kernel_type = 'MahalanobisLaplace'
else:
    kernel_type = 'Matern'

folder_save = f'NLL_isotropic_{kernel_type}'
dtype  = torch.float32

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

if not os.path.exists(fr'src\Fig\behave_over_iteration\NLL_preproc_tr_norm\{folder_save}'):
    os.makedirs(fr'src\Fig\behave_over_iteration\NLL_preproc_tr_norm\{folder_save}')
else:
    input(f"Folder src\Fig\\behave_over_iteration\\NLL_preproc_tr_norm\\{folder_save} already exists. Press Enter to continue and overwrite, or Ctrl+C to abort.")
if not os.path.exists(fr'src\RFM_behaviour\Data\NLL_preproc_tr_norm\{folder_save}'):
    os.makedirs(fr'src\RFM_behaviour\Data\NLL_preproc_tr_norm\{folder_save}')
else:
    input(f"Folder src\RFM_behaviour\Data\\NLL_preproc_tr_norm\\{folder_save} already exists. Press Enter to continue and overwrite, or Ctrl+C to abort.")



# def mask_mvn(mvn: MultivariateNormal, mask: torch.Tensor, jitter=1e-3) -> MultivariateNormal:
#     """
#     Returns a new MultivariateNormal containing only the indices where mask == True.
#     Args:
#         mvn (MultivariateNormal): The original multivariate normal distribution.
#         mask (torch.Tensor): A boolean tensor indicating which indices to keep.
#     Returns:
#         MultivariateNormal: The masked multivariate normal distribution.
#     """
#     idx = mask.nonzero(as_tuple=False).squeeze(-1)  # get indices where mask is True

#     mean = mvn.loc[idx]  # or mvn.mean[idx]
#     cov = mvn.covariance_matrix[idx][:, idx]  # to select rows and columns corresponding to the good points
#     cov = 0.5*(cov + cov.transpose(-1,-2))
#     cov += jitter * torch.eye(cov.size(-1), dtype=cov.dtype, device=cov.device)  # add jitter for numerical stability

#     return MultivariateNormal(mean, cov)


def mask_mvn(mvn, mask, jitter=1e-3):
    idx = mask.nonzero(as_tuple=False).squeeze(-1)

    mean = mvn.loc[idx]
    cov = mvn.covariance_matrix[idx][:, idx]
    cov = 0.5 * (cov + cov.transpose(-1, -2))

    eye = torch.eye(cov.size(-1), dtype=cov.dtype, device=cov.device)
    for _ in range(3):
        try:
            return MultivariateNormal(mean, cov + jitter * eye)
        except ValueError:
            jitter *= 10  # aumenta finché passa

    # fallback (vedi opzione 2)
    var = cov.diag().clamp_min(1e-6)
    return MultivariateNormal(mean, torch.diag_embed(var))

for dim in list_dim:
    if bool_Laplacian:
        print(f"Running experiments for dim={dim} with Mahalanobis Laplacian kernel")
        list_rmse_test_gp_full = []; list_nll_gp_full = []; list_nll_train_gp_full = []

    list_rmse_test_gp = []; list_nll_gp = []; list_nll_train_gp = []

    list_rmse_test_rfm = []; list_nll_rfm = []; list_nll_train_rfm = []

    list_rmse_test_rfm_ARD = []; list_nll_rfm_ARD = []; list_nll_train_rfm_ARD = []

    list_rmse_test_rfm_ARD_each_iter = []; list_nll_rfm_ARD_each_iter = []; list_nll_train_rfm_ARD_each_iter = []

    if not bool_toy_data:
        print(f"Running experiments for dim={dim} with synthetic data")
        rmse_test_realK_allseeds = []

    for seed in list_seed:
        torch.manual_seed(seed)
        np.random.seed(seed)
        
        for n in list_n:
            # print(f"Seed {seed}, n={n}, dim={dim}")
            if bool_toy_data:
                X_train_rot_full, y_train_rot_full, X_test_rot, y_test_rot = toy_data(n=n, d=dim, n_test=test_n, seed=seed)
                print(f"Generated toy data with n={n}, dim={dim}, seed={seed}")
            else:
                # create the train and test data outside the loop with the highest n, then just select the first n points for each n in list_n
                X_train_rot_full, y_train_rot_full, X_test_rot, y_test_rot, M_true_rot, mu_te_rot, z_train_rot, z_test_rot = create_synth_joint(
                    n=n, d=dim, m_test=test_n, gamma=1, var=1.0, rotate=True, seed=seed, force_zeros=None, kernel_type=kernel_type, isotropic=bool_isotropic
                )
                print(f"Generated syntetic data with n={n}, dim={dim}, seed={seed}")

            

            Xscaler = TorchStandardScaler()
            yscaler = TorchStandardScaler()

            X_train = Xscaler.fit_transform(torch.tensor(X_train_rot_full, dtype=torch.float64)).numpy()
            X_test = Xscaler.transform(torch.tensor(X_test_rot, dtype=torch.float64)).numpy()

            y_train = yscaler.fit_transform(torch.tensor(y_train_rot_full, dtype=torch.float64)).numpy()
            y_test = yscaler.transform(torch.tensor(y_test_rot, dtype=torch.float64)).numpy()

            if bool_Laplacian:
                model_gp_full, likelihood_gp_full, K_gp_full, list_loss_gp_full, M_gp_full, gamma_gp_full, list_rmse_train_gp_full, _, _, _, _ = train_gp(
                        T=T_gp, X_train=torch.tensor(X_train, dtype=dtype), y_train=torch.tensor(y_train, dtype=dtype), X_test=None, y_test=None, full_metric=True, trace_norm=True, kernel_type=kernel_type
                    )
                model_gp_full = model_gp_full.to(device); likelihood_gp_full = likelihood_gp_full.to(device)
                model_gp_full.eval(); likelihood_gp_full.eval()

            model_gp, likelihood_gp, K_gp, list_loss_gp, M_gp, gamma_gp, list_rmse_train_gp, _, _, _, _ = train_gp(
                    T=T_gp, X_train=torch.tensor(X_train, dtype=dtype), y_train=torch.tensor(y_train, dtype=dtype), X_test=None, y_test=None, full_metric=False, trace_norm=True, kernel_type=kernel_type
                )
            
            model_gp = model_gp.to(device); likelihood_gp = likelihood_gp.to(device)

            rfm_model = RFM(
                            X_train=X_train, y_train=y_train.flatten(), T=3, norm_control=False, gamma=1.0, eps=1e-3, lam=1e-3, ARD=False, each_iter=False, kernel_type=kernel_type
                        )

            rfm_model.fit(trace_norm=True)

            rfm_model_ARD_each_iter = RFM(
                            X_train=X_train, y_train=y_train.flatten(), T=3, norm_control=False, gamma=1.0, eps=1e-3, lam=1e-3, ARD=True, each_iter=True, kernel_type=kernel_type
                        )

            rfm_model_ARD_each_iter.fit(trace_norm=True)

            rfm_model_ARD = RFM(
                            X_train=X_train, y_train=y_train.flatten(), T=3, norm_control=False, gamma=1.0, eps=1e-3, lam=1e-3, ARD=True, each_iter=False, kernel_type=kernel_type
                        )

            rfm_model_ARD.fit(trace_norm=True)

            gp_rfm_ARD_each_iter, likelihood_rfm_ARD_each_iter = get_gpy_model(
                Xtr=X_train, ytr=y_train.flatten(), gamma_=rfm_model_ARD_each_iter.gamma, var_=1.0, no_noise=False, M_=rfm_model_ARD_each_iter.M_rfm, trace_norm=True, kernel_type=kernel_type
            )

            gp_rfm_ARD, likelihood_rfm_ARD = get_gpy_model(
                Xtr=X_train, ytr=y_train.flatten(), gamma_=rfm_model_ARD.gamma, var_=1.0, no_noise=False, M_=rfm_model_ARD.M_rfm, trace_norm=True, kernel_type=kernel_type
            )

            gp_rfm, likelihood_rfm = get_gpy_model(
                Xtr=X_train, ytr=y_train.flatten(), gamma_=rfm_model.gamma, var_=1.0, no_noise=False, M_=rfm_model.M_rfm, trace_norm=True, kernel_type=kernel_type
            )

            gp_rfm_ARD_each_iter = gp_rfm_ARD_each_iter.to(device); likelihood_rfm_ARD_each_iter = likelihood_rfm_ARD_each_iter.to(device)
            gp_rfm_ARD = gp_rfm_ARD.to(device); likelihood_rfm_ARD = likelihood_rfm_ARD.to(device)
            gp_rfm = gp_rfm.to(device); likelihood_rfm = likelihood_rfm.to(device)

            train_x = torch.tensor(X_train, dtype=dtype).to(device); train_y = torch.tensor(y_train.flatten(), dtype=dtype).to(device); test_x = torch.tensor(X_test,  dtype=dtype).to(device); test_y = torch.tensor(y_test.flatten(), dtype=dtype).to(device)
            
            model_gp.eval(); likelihood_gp.eval(); gp_rfm.eval(); likelihood_rfm.eval(); gp_rfm_ARD.eval(); likelihood_rfm_ARD.eval(); gp_rfm_ARD_each_iter.eval(); likelihood_rfm_ARD_each_iter.eval()

            with torch.no_grad(), gpytorch.settings.fast_pred_var(False), gpytorch.settings.cholesky_jitter(1e-3):
                if bool_Laplacian:
                    pred_gp_full = likelihood_gp_full(model_gp_full(test_x))
                    pred_y_train_gp_full = likelihood_gp_full(model_gp_full(train_x))
                pred_gp = likelihood_gp(model_gp(test_x))
                pred_rfm = likelihood_rfm(gp_rfm(test_x))
                pred_rfm_ARD = likelihood_rfm_ARD(gp_rfm_ARD(test_x))
                pred_rfm_ARD_each_iter = likelihood_rfm_ARD_each_iter(gp_rfm_ARD_each_iter(test_x))

                pred_y_train_gp = likelihood_gp(model_gp(train_x))  
                pred_y_train_rfm = likelihood_rfm(gp_rfm(train_x))
                pred_y_train_rfm_ARD = likelihood_rfm_ARD(gp_rfm_ARD(train_x))
                pred_y_train_rfm_ARD_each_iter = likelihood_rfm_ARD_each_iter(gp_rfm_ARD_each_iter(train_x))
                # check if there are any nan and count them
                nan_count = torch.isnan(pred_y_train_rfm_ARD_each_iter.stddev).sum().item()
                if nan_count > 0:
                    print(f"Warning: There are {nan_count} NaN values in pred_y_train_rfm_ARD_each_iter.stddev")
                    if nan_count > train_x.shape[0] *0.2:
                        assert False, "Too many NaN values in pred_y_train_rfm_ARD_each_iter.stddev, aborting."
                        
                    mask = ~torch.isnan(pred_y_train_rfm_ARD_each_iter.stddev)
                    # take out those points from everything, also the other predictions and train data
                    train_x = train_x[mask]; train_y = train_y[mask]
                    if bool_Laplacian:
                        pred_y_train_gp_full = mask_mvn(pred_y_train_gp_full, mask)
                    pred_y_train_gp = mask_mvn(pred_y_train_gp, mask)
                    pred_y_train_rfm = mask_mvn(pred_y_train_rfm, mask)
                    pred_y_train_rfm_ARD = mask_mvn(pred_y_train_rfm_ARD, mask)
                    pred_y_train_rfm_ARD_each_iter = mask_mvn(pred_y_train_rfm_ARD_each_iter, mask)
                
                nan_count_test = torch.isnan(pred_rfm_ARD_each_iter.stddev).sum().item()
                if nan_count_test > 0:
                    print(f"Warning: There are {nan_count_test} NaN values in pred_rfm_ARD_each_iter.stddev")
                    if nan_count_test > test_x.shape[0] *0.2:
                        assert False, "Too many NaN values in pred_rfm_ARD_each_iter.stddev, aborting."
                        
                    mask_test = ~torch.isnan(pred_rfm_ARD_each_iter.stddev)
                    test_x = test_x[mask_test]; test_y = test_y[mask_test]
                    if bool_Laplacian:
                        pred_gp_full = mask_mvn(pred_gp_full, mask_test)
                    pred_gp = mask_mvn(pred_gp, mask_test)
                    pred_rfm = mask_mvn(pred_rfm, mask_test)
                    pred_rfm_ARD = mask_mvn(pred_rfm_ARD, mask_test)
                    pred_rfm_ARD_each_iter = mask_mvn(pred_rfm_ARD_each_iter, mask_test)

            # unnormalize the predictions
            
            pred_gp_mean_unnorm = yscaler.inverse_transform(pred_gp.mean); pred_rfm_mean_unnorm = yscaler.inverse_transform(pred_rfm.mean); pred_rfm_ARD_mean_unnorm = yscaler.inverse_transform(pred_rfm_ARD.mean); pred_rfm_ARD_each_iter_mean_unnorm = yscaler.inverse_transform(pred_rfm_ARD_each_iter.mean); test_y_unnorm = yscaler.inverse_transform(test_y); train_y_unnorm = yscaler.inverse_transform(train_y)
            pred_y_train_gp_unnorm = yscaler.inverse_transform(pred_y_train_gp.mean); pred_y_train_rfm_unnorm = yscaler.inverse_transform(pred_y_train_rfm.mean); pred_y_train_rfm_ARD_unnorm = yscaler.inverse_transform(pred_y_train_rfm_ARD.mean); pred_y_train_rfm_ARD_each_iter_unnorm = yscaler.inverse_transform(pred_y_train_rfm_ARD_each_iter.mean) 
            list_rmse_test_gp.append(torch.sqrt(torch.mean((pred_gp_mean_unnorm - test_y_unnorm)**2)).item()); list_rmse_test_rfm_ARD_each_iter.append(torch.sqrt(torch.mean((pred_rfm_ARD_each_iter_mean_unnorm - test_y_unnorm)**2)).item()); list_rmse_test_rfm_ARD.append(torch.sqrt(torch.mean((pred_rfm_ARD_mean_unnorm - test_y_unnorm)**2)).item()); list_rmse_test_rfm.append(torch.sqrt(torch.mean((pred_rfm_mean_unnorm - test_y_unnorm)**2)).item())
            if bool_Laplacian:
                pred_gp_full_mean_unnorm = yscaler.inverse_transform(pred_gp_full.mean); pred_y_train_gp_full_unnorm = yscaler.inverse_transform(pred_y_train_gp_full.mean)
                list_rmse_test_gp_full.append(torch.sqrt(torch.mean((pred_gp_full_mean_unnorm - test_y_unnorm)**2)).item())

            # add the rmse of the real gp model on test data
            if not bool_toy_data:
                y_true_pred = torch.tensor(mu_te_rot, dtype=torch.float64)
                y_true_test = torch.tensor(y_test_rot, dtype=torch.float64)

                rmse_true = torch.sqrt(torch.mean((y_true_pred - y_true_test)**2)).item()
                rmse_test_realK_allseeds.append(rmse_true)
            
            with torch.no_grad(), gpytorch.settings.fast_pred_var(),  gpytorch.settings.cholesky_jitter(1e-3):
                # --- NMLL TRAIN, TEST ---
                pred_gp_train_std = pred_y_train_gp.stddev
                pred_gp_train_std = yscaler.inverse_transform_std(pred_gp_train_std)
                cov_mat_gp_train = torch.diag_embed(pred_gp_train_std ** 2)
                mvn_gp_train = torch.distributions.MultivariateNormal(pred_y_train_gp_unnorm, cov_mat_gp_train)
                nll_gp_train = -mvn_gp_train.log_prob(train_y_unnorm) / train_y.shape[0]
                pred_gp_test_std = pred_gp.stddev
                pred_gp_test_std = yscaler.inverse_transform_std(pred_gp_test_std)
                cov_mat_gp_test = torch.diag_embed(pred_gp_test_std ** 2)
                mvn_gp_test = torch.distributions.MultivariateNormal(pred_gp_mean_unnorm, cov_mat_gp_test)
                nll_gp_test = -mvn_gp_test.log_prob(test_y_unnorm) / test_y.shape[0]

                if bool_Laplacian:
                    pred_gp_full_train_std = pred_y_train_gp_full.stddev
                    pred_gp_full_train_std = yscaler.inverse_transform_std(pred_gp_full_train_std)
                    cov_mat_gp_full_train = torch.diag_embed(pred_gp_full_train_std ** 2)
                    mvn_gp_full_train = torch.distributions.MultivariateNormal(pred_y_train_gp_full_unnorm, cov_mat_gp_full_train)
                    nll_gp_full_train = -mvn_gp_full_train.log_prob(train_y_unnorm) / train_y.shape[0]
                    pred_gp_full_test_std = pred_gp_full.stddev
                    pred_gp_full_test_std = yscaler.inverse_transform_std(pred_gp_full_test_std)
                    cov_mat_gp_full_test = torch.diag_embed(pred_gp_full_test_std ** 2)
                    mvn_gp_full_test = torch.distributions.MultivariateNormal(pred_gp_full_mean_unnorm, cov_mat_gp_full_test)
                    nll_gp_full_test = -mvn_gp_full_test.log_prob(test_y_unnorm) / test_y.shape[0]

                pred_rfm_train_std = pred_y_train_rfm.stddev
                pred_rfm_train_std = yscaler.inverse_transform_std(pred_rfm_train_std)
                cov_mat_rfm_train = torch.diag_embed(pred_rfm_train_std ** 2)   
                mvn_rfm_train = torch.distributions.MultivariateNormal(pred_y_train_rfm_unnorm, cov_mat_rfm_train)
                nll_rfm_train = -mvn_rfm_train.log_prob(train_y_unnorm) / train_y.shape[0]
                pred_rfm_test_std = pred_rfm.stddev
                pred_rfm_test_std = yscaler.inverse_transform_std(pred_rfm_test_std)
                cov_mat_rfm_test = torch.diag_embed(pred_rfm_test_std ** 2)
                mvn_rfm_test = torch.distributions.MultivariateNormal(pred_rfm_mean_unnorm, cov_mat_rfm_test)
                nll_rfm_test = -mvn_rfm_test.log_prob(test_y_unnorm) / test_y.shape[0]

                pred_rfm_ARD_train_std = pred_y_train_rfm_ARD.stddev
                pred_rfm_ARD_train_std = yscaler.inverse_transform_std(pred_rfm_ARD_train_std)
                cov_mat_rfm_ARD_train = torch.diag_embed(pred_rfm_ARD_train_std ** 2)
                mvn_rfm_ARD_train = torch.distributions.MultivariateNormal(pred_y_train_rfm_ARD_unnorm, cov_mat_rfm_ARD_train)
                nll_rfm_ARD_train = -mvn_rfm_ARD_train.log_prob(train_y_unnorm) / train_y.shape[0]
                pred_rfm_ARD_test_std = pred_rfm_ARD.stddev
                pred_rfm_ARD_test_std = yscaler.inverse_transform_std(pred_rfm_ARD_test_std)
                cov_mat_rfm_ARD_test = torch.diag_embed(pred_rfm_ARD_test_std ** 2)
                mvn_rfm_ARD_test = torch.distributions.MultivariateNormal(pred_rfm_ARD_mean_unnorm, cov_mat_rfm_ARD_test)
                nll_rfm_ARD_test = -mvn_rfm_ARD_test.log_prob(test_y_unnorm) / test_y.shape[0]

                pred_rfm_ARD_each_iter_train_std = pred_y_train_rfm_ARD_each_iter.stddev
                pred_rfm_ARD_each_iter_train_std = yscaler.inverse_transform_std(pred_rfm_ARD_each_iter_train_std)
                cov_mat_rfm_ARD_each_iter_train = torch.diag_embed(pred_rfm_ARD_each_iter_train_std ** 2)
                mvn_rfm_ARD_each_iter_train = torch.distributions.MultivariateNormal(pred_y_train_rfm_ARD_each_iter_unnorm, cov_mat_rfm_ARD_each_iter_train)
                nll_rfm_ARD_each_iter_train = -mvn_rfm_ARD_each_iter_train.log_prob(train_y_unnorm) / train_y.shape[0]
                pred_rfm_ARD_each_iter_test_std = pred_rfm_ARD_each_iter.stddev
                pred_rfm_ARD_each_iter_test_std = yscaler.inverse_transform_std(pred_rfm_ARD_each_iter_test_std)
                cov_mat_rfm_ARD_each_iter_test = torch.diag_embed(pred_rfm_ARD_each_iter_test_std ** 2)
                mvn_rfm_ARD_each_iter_test = torch.distributions.MultivariateNormal(pred_rfm_ARD_each_iter_mean_unnorm, cov_mat_rfm_ARD_each_iter_test)
                nll_rfm_ARD_each_iter_test = -mvn_rfm_ARD_each_iter_test.log_prob(test_y_unnorm) / test_y.shape[0]

                list_nll_train_gp.append(nll_gp_train.item()); list_nll_train_rfm.append(nll_rfm_train.item()); list_nll_train_rfm_ARD.append(nll_rfm_ARD_train.item()); list_nll_train_rfm_ARD_each_iter.append(nll_rfm_ARD_each_iter_train.item())
                list_nll_gp.append(nll_gp_test.item()); list_nll_rfm.append(nll_rfm_test.item()); list_nll_rfm_ARD.append(nll_rfm_ARD_test.item()); list_nll_rfm_ARD_each_iter.append(nll_rfm_ARD_each_iter_test.item())
                if bool_Laplacian:
                    list_nll_train_gp_full.append(nll_gp_full_train.item()); list_nll_gp_full.append(nll_gp_full_test.item())
     

    # nll_gp_full_np = np.array(list_nll_gp_full).reshape(len(list_seed), len(list_n)); nll_gp_full_mean = nll_gp_full_np.mean(axis=0); nll_gp_full_std = nll_gp_full_np.std(axis=0)
    nll_gp_np = np.array(list_nll_gp).reshape(len(list_seed), len(list_n));  nll_rfm_np = np.array(list_nll_rfm).reshape(len(list_seed), len(list_n)); nll_rfm_ARD_np = np.array(list_nll_rfm_ARD).reshape(len(list_seed), len(list_n)); nll_rfm_ARD_each_iter_np = np.array(list_nll_rfm_ARD_each_iter).reshape(len(list_seed), len(list_n))
    nll_gp_mean = nll_gp_np.mean(axis=0); nll_rfm_mean = nll_rfm_np.mean(axis=0); nll_rfm_ARD_mean = nll_rfm_ARD_np.mean(axis=0); nll_rfm_ARD_each_iter_mean = nll_rfm_ARD_each_iter_np.mean(axis=0)
    nll_gp_std = nll_gp_np.std(axis=0); nll_rfm_std = nll_rfm_np.std(axis=0); nll_rfm_ARD_std = nll_rfm_ARD_np.std(axis=0); nll_rfm_ARD_each_iter_std = nll_rfm_ARD_each_iter_np.std(axis=0)

    # nll_train_gp_full_np = np.array(list_nll_train_gp_full).reshape(len(list_seed), len(list_n)); nll_train_gp_full_mean = nll_train_gp_full_np.mean(axis=0); nll_train_gp_full_std = nll_train_gp_full_np.std(axis=0)
    nll_train_gp_np = np.array(list_nll_train_gp).reshape(len(list_seed), len(list_n)); nll_train_rfm_np = np.array(list_nll_train_rfm).reshape(len(list_seed), len(list_n)); nll_train_rfm_ARD_np = np.array(list_nll_train_rfm_ARD).reshape(len(list_seed), len(list_n)); nll_train_rfm_ARD_each_iter_np = np.array(list_nll_train_rfm_ARD_each_iter).reshape(len(list_seed), len(list_n))
    nll_train_gp_mean = nll_train_gp_np.mean(axis=0); nll_train_rfm_mean = nll_train_rfm_np.mean(axis=0); nll_train_rfm_ARD_mean = nll_train_rfm_ARD_np.mean(axis=0); nll_train_rfm_ARD_each_iter_mean = nll_train_rfm_ARD_each_iter_np.mean(axis=0)
    nll_train_gp_std = nll_train_gp_np.std(axis=0); nll_train_rfm_std = nll_train_rfm_np.std(axis=0); nll_train_rfm_ARD_std = nll_train_rfm_ARD_np.std(axis=0); nll_train_rfm_ARD_each_iter_std = nll_train_rfm_ARD_each_iter_np.std(axis=0)

    # rmse_test_gp_full_np = np.array(list_rmse_test_gp_full).reshape(len(list_seed), len(list_n)); rmse_test_gp_full_mean = rmse_test_gp_full_np.mean(axis=0); rmse_test_gp_full_std = rmse_test_gp_full_np.std(axis=0)
    rmse_test_gp_np = np.array(list_rmse_test_gp).reshape(len(list_seed), len(list_n)); rmse_test_rfm_np = np.array(list_rmse_test_rfm).reshape(len(list_seed), len(list_n)); rmse_test_rfm_ARD_np = np.array(list_rmse_test_rfm_ARD).reshape(len(list_seed), len(list_n)); rmse_test_rfm_ARD_each_iter_np = np.array(list_rmse_test_rfm_ARD_each_iter).reshape(len(list_seed), len(list_n))
    rmse_test_gp_mean = rmse_test_gp_np.mean(axis=0);  rmse_test_rfm_mean = rmse_test_rfm_np.mean(axis=0); rmse_test_rfm_ARD_mean = rmse_test_rfm_ARD_np.mean(axis=0); rmse_test_rfm_ARD_each_iter_mean = rmse_test_rfm_ARD_each_iter_np.mean(axis=0)
    rmse_test_gp_std = rmse_test_gp_np.std(axis=0); rmse_test_rfm_std = rmse_test_rfm_np.std(axis=0); rmse_test_rfm_ARD_std = rmse_test_rfm_ARD_np.std(axis=0); rmse_test_rfm_ARD_each_iter_std = rmse_test_rfm_ARD_each_iter_np.std(axis=0)

    if bool_Laplacian:
        nll_gp_full_np = np.array(list_nll_gp_full).reshape(len(list_seed), len(list_n)); nll_gp_full_mean = nll_gp_full_np.mean(axis=0); nll_gp_full_std = nll_gp_full_np.std(axis=0)
        nll_train_gp_full_np = np.array(list_nll_train_gp_full).reshape(len(list_seed), len(list_n)); nll_train_gp_full_mean = nll_train_gp_full_np.mean(axis=0); nll_train_gp_full_std = nll_train_gp_full_np.std(axis=0)
        rmse_test_gp_full_np = np.array(list_rmse_test_gp_full).reshape(len(list_seed), len(list_n)); rmse_test_gp_full_mean = rmse_test_gp_full_np.mean(axis=0); rmse_test_gp_full_std = rmse_test_gp_full_np.std(axis=0)
    
    if not bool_toy_data:
        rmse_test_realK_allseeds_np = np.array(rmse_test_realK_allseeds).reshape(len(list_seed), len(list_n))
        rmse_test_realK_mean = rmse_test_realK_allseeds_np.mean(axis=0)
        rmse_test_realK_std = rmse_test_realK_allseeds_np.std(axis=0)

    if bool_Laplacian and bool_toy_data:
        np.savez(fr'src\RFM_behaviour\Data\\NLL_preproc_tr_norm\\{folder_save}\NLL_data_d{dim}.npz',
                list_n=list_n,
                dim=dim,
                nll_gp_full_np = np.array(list_nll_gp_full).reshape(len(list_seed), len(list_n)),
                nll_gp_np = np.array(list_nll_gp).reshape(len(list_seed), len(list_n)),
                nll_rfm_ARD_each_iter_np = np.array(list_nll_rfm_ARD_each_iter).reshape(len(list_seed), len(list_n)),
                nll_rfm_ARD_np = np.array(list_nll_rfm_ARD).reshape(len(list_seed), len(list_n)),
                nll_rfm_np = np.array(list_nll_rfm).reshape(len(list_seed), len(list_n)),
                nll_train_gp_full_np = np.array(list_nll_train_gp_full).reshape(len(list_seed), len(list_n)),
                nll_train_gp_np = np.array(list_nll_train_gp).reshape(len(list_seed), len(list_n)),
                nll_train_rfm_ARD_each_iter_np = np.array(list_nll_train_rfm_ARD_each_iter).reshape(len(list_seed), len(list_n)),
                nll_train_rfm_ARD_np = np.array(list_nll_train_rfm_ARD).reshape(len(list_seed), len(list_n)),
                nll_train_rfm_np = np.array(list_nll_train_rfm).reshape(len(list_seed), len(list_n)),
                rmse_test_gp_full_np = np.array(list_rmse_test_gp_full).reshape(len(list_seed), len(list_n)),
                rmse_test_gp_np = np.array(list_rmse_test_gp).reshape(len(list_seed), len(list_n)),
                rmse_test_rfm_ARD_each_iter_np = np.array(list_rmse_test_rfm_ARD_each_iter).reshape(len(list_seed), len(list_n)),
                rmse_test_rfm_ARD_np = np.array(list_rmse_test_rfm_ARD).reshape(len(list_seed), len(list_n)),
                rmse_test_rfm_np = np.array(list_rmse_test_rfm).reshape(len(list_seed), len(list_n)),
                )
    elif not bool_Laplacian and not bool_toy_data:
        np.savez(fr'src\RFM_behaviour\Data\\NLL_preproc_tr_norm\\{folder_save}\NLL_data_d{dim}.npz',
                list_n=list_n,
                dim=dim,
                # nll_gp_full_np = np.array(list_nll_gp_full).reshape(len(list_seed), len(list_n)),
                nll_gp_np = np.array(list_nll_gp).reshape(len(list_seed), len(list_n)),
                nll_rfm_ARD_each_iter_np = np.array(list_nll_rfm_ARD_each_iter).reshape(len(list_seed), len(list_n)),
                nll_rfm_ARD_np = np.array(list_nll_rfm_ARD).reshape(len(list_seed), len(list_n)),
                nll_rfm_np = np.array(list_nll_rfm).reshape(len(list_seed), len(list_n)),
                # nll_train_gp_full_np = np.array(list_nll_train_gp_full).reshape(len(list_seed), len(list_n)),
                nll_train_gp_np = np.array(list_nll_train_gp).reshape(len(list_seed), len(list_n)),
                nll_train_rfm_ARD_each_iter_np = np.array(list_nll_train_rfm_ARD_each_iter).reshape(len(list_seed), len(list_n)),
                nll_train_rfm_ARD_np = np.array(list_nll_train_rfm_ARD).reshape(len(list_seed), len(list_n)),
                nll_train_rfm_np = np.array(list_nll_train_rfm).reshape(len(list_seed), len(list_n)),
                # rmse_test_gp_full_np = np.array(list_rmse_test_gp_full).reshape(len(list_seed), len(list_n)),
                rmse_test_gp_np = np.array(list_rmse_test_gp).reshape(len(list_seed), len(list_n)),
                rmse_test_rfm_ARD_each_iter_np = np.array(list_rmse_test_rfm_ARD_each_iter).reshape(len(list_seed), len(list_n)),
                rmse_test_rfm_ARD_np = np.array(list_rmse_test_rfm_ARD).reshape(len(list_seed), len(list_n)),
                rmse_test_rfm_np = np.array(list_rmse_test_rfm).reshape(len(list_seed), len(list_n)),
                rmse_test_realK_allseeds = np.array(rmse_test_realK_allseeds).reshape(len(list_seed), len(list_n))
                )
    elif bool_Laplacian and not bool_toy_data:
        np.savez(fr'src\RFM_behaviour\Data\\NLL_preproc_tr_norm\\{folder_save}\NLL_data_d{dim}.npz',
            list_n=list_n,
            dim=dim,
            nll_gp_full_np = np.array(list_nll_gp_full).reshape(len(list_seed), len(list_n)),
            nll_gp_np = np.array(list_nll_gp).reshape(len(list_seed), len(list_n)),
            nll_rfm_ARD_each_iter_np = np.array(list_nll_rfm_ARD_each_iter).reshape(len(list_seed), len(list_n)),
            nll_rfm_ARD_np = np.array(list_nll_rfm_ARD).reshape(len(list_seed), len(list_n)),
            nll_rfm_np = np.array(list_nll_rfm).reshape(len(list_seed), len(list_n)),
            nll_train_gp_full_np = np.array(list_nll_train_gp_full).reshape(len(list_seed), len(list_n)),
            nll_train_gp_np = np.array(list_nll_train_gp).reshape(len(list_seed), len(list_n)),
            nll_train_rfm_ARD_each_iter_np = np.array(list_nll_train_rfm_ARD_each_iter).reshape(len(list_seed), len(list_n)),
            nll_train_rfm_ARD_np = np.array(list_nll_train_rfm_ARD).reshape(len(list_seed), len(list_n)),
            nll_train_rfm_np = np.array(list_nll_train_rfm).reshape(len(list_seed), len(list_n)),
            rmse_test_gp_full_np = np.array(list_rmse_test_gp_full).reshape(len(list_seed), len(list_n)),
            rmse_test_gp_np = np.array(list_rmse_test_gp).reshape(len(list_seed), len(list_n)),
            rmse_test_rfm_ARD_each_iter_np = np.array(list_rmse_test_rfm_ARD_each_iter).reshape(len(list_seed), len(list_n)),
            rmse_test_rfm_ARD_np = np.array(list_rmse_test_rfm_ARD).reshape(len(list_seed), len(list_n)),
            rmse_test_rfm_np = np.array(list_rmse_test_rfm).reshape(len(list_seed), len(list_n)),
            rmse_test_realK_allseeds = np.array(rmse_test_realK_allseeds).reshape(len(list_seed), len(list_n))
            )
    else:
        np.savez(fr'src\RFM_behaviour\Data\\NLL_preproc_tr_norm\\{folder_save}\NLL_data_d{dim}.npz',
                list_n=list_n,
                dim=dim,
                # nll_gp_full_np = np.array(list_nll_gp_full).reshape(len(list_seed), len(list_n)),
                nll_gp_np = np.array(list_nll_gp).reshape(len(list_seed), len(list_n)),
                nll_rfm_ARD_each_iter_np = np.array(list_nll_rfm_ARD_each_iter).reshape(len(list_seed), len(list_n)),
                nll_rfm_ARD_np = np.array(list_nll_rfm_ARD).reshape(len(list_seed), len(list_n)),
                nll_rfm_np = np.array(list_nll_rfm).reshape(len(list_seed), len(list_n)),
                # nll_train_gp_full_np = np.array(list_nll_train_gp_full).reshape(len(list_seed), len(list_n)),
                nll_train_gp_np = np.array(list_nll_train_gp).reshape(len(list_seed), len(list_n)),
                nll_train_rfm_ARD_each_iter_np = np.array(list_nll_train_rfm_ARD_each_iter).reshape(len(list_seed), len(list_n)),
                nll_train_rfm_ARD_np = np.array(list_nll_train_rfm_ARD).reshape(len(list_seed), len(list_n)),
                nll_train_rfm_np = np.array(list_nll_train_rfm).reshape(len(list_seed), len(list_n)),
                # rmse_test_gp_full_np = np.array(list_rmse_test_gp_full).reshape(len(list_seed), len(list_n)),
                rmse_test_gp_np = np.array(list_rmse_test_gp).reshape(len(list_seed), len(list_n)),
                rmse_test_rfm_ARD_each_iter_np = np.array(list_rmse_test_rfm_ARD_each_iter).reshape(len(list_seed), len(list_n)),
                rmse_test_rfm_ARD_np = np.array(list_rmse_test_rfm_ARD).reshape(len(list_seed), len(list_n)),
                rmse_test_rfm_np = np.array(list_rmse_test_rfm).reshape(len(list_seed), len(list_n)),
                # rmse_test_realK_allseeds = np.array(rmse_test_realK_allseeds).reshape(len(list_seed), len(list_n))
                )


    plt.figure(figsize=(12, 8))
    if bool_Laplacian:
        plt.plot(list_n, rmse_test_gp_full_mean, label='GP Full', marker='o', linewidth=2, color='blue')
        plt.fill_between(list_n, rmse_test_gp_full_mean - rmse_test_gp_full_std, rmse_test_gp_full_mean + rmse_test_gp_full_std, alpha=0.2, color='blue')
    plt.plot(list_n, rmse_test_gp_mean, label='GP', marker='o', linewidth=2, color='violet')
    plt.fill_between(list_n, rmse_test_gp_mean - rmse_test_gp_std, rmse_test_gp_mean + rmse_test_gp_std, alpha=0.2, color='violet')
    plt.plot(list_n, rmse_test_rfm_ARD_mean, label='RFM ARD end', marker='o', linewidth=2, color='green')
    plt.fill_between(list_n, rmse_test_rfm_ARD_mean - rmse_test_rfm_ARD_std, rmse_test_rfm_ARD_mean + rmse_test_rfm_ARD_std, alpha=0.2, color='green')
    plt.plot(list_n, rmse_test_rfm_mean, label='RFM no ARD', marker='o', linewidth=2, color='red')
    plt.fill_between(list_n, rmse_test_rfm_mean - rmse_test_rfm_std, rmse_test_rfm_mean + rmse_test_rfm_std, alpha=0.2, color='red')
    plt.plot(list_n, rmse_test_rfm_ARD_each_iter_mean, label='RFM ARD each it', marker='o', linewidth=2, color='peru')
    plt.fill_between(list_n, rmse_test_rfm_ARD_each_iter_mean - rmse_test_rfm_ARD_each_iter_std, rmse_test_rfm_ARD_each_iter_mean + rmse_test_rfm_ARD_each_iter_std, alpha=0.2, color='peru')
    if not bool_toy_data:
        plt.plot(list_n, rmse_test_realK_mean, label='Real K', marker='o', linestyle='--', linewidth=2, color='black')
        plt.fill_between(list_n, rmse_test_realK_mean - rmse_test_realK_std, rmse_test_realK_mean + rmse_test_realK_std, alpha=0.2, color='black')
    plt.xlabel('Number of training points n', fontsize=14, fontweight='bold')
    plt.ylabel('RMSE', fontsize=14, fontweight='bold')
    plt.title(f'RMSE vs Number of Training Points (d={dim})', fontsize=16, fontweight='bold')
    plt.xticks(fontsize=12)
    plt.yticks(fontsize=12)
    plt.yscale('log')
    plt.legend()
    plt.grid(True, which="both", ls="--", linewidth=0.5)
    plt.savefig(fr'src\Fig\behave_over_iteration\\NLL_preproc_tr_norm\\{folder_save}\rmse_d{dim}.png')
    plt.close()

    plt.figure(figsize=(12, 8))
    if bool_Laplacian:
        plt.plot(list_n, nll_train_gp_full_mean, label='GP Full', marker='o', linewidth=2, color='blue')
        plt.fill_between(list_n, nll_train_gp_full_mean - nll_train_gp_full_std, nll_train_gp_full_mean + nll_train_gp_full_std, alpha=0.2, color='blue')
    plt.plot(list_n, nll_train_gp_mean, label='GP', marker='o', linewidth=2, color='violet')
    plt.fill_between(list_n, nll_train_gp_mean - nll_train_gp_std, nll_train_gp_mean + nll_train_gp_std, alpha=0.2, color='violet')
    plt.plot(list_n, nll_train_rfm_ARD_mean, label='RFM ARD end', marker='o', linewidth=2, color='green')
    plt.fill_between(list_n, nll_train_rfm_ARD_mean - nll_train_rfm_ARD_std, nll_train_rfm_ARD_mean + nll_train_rfm_ARD_std, alpha=0.2, color='green')
    plt.plot(list_n, nll_train_rfm_mean, label='RFM no ARD', marker='o', linewidth=2, color='red')
    plt.fill_between(list_n, nll_train_rfm_mean - nll_train_rfm_std, nll_train_rfm_mean + nll_train_rfm_std, alpha=0.2, color='red')
    plt.plot(list_n, nll_train_rfm_ARD_each_iter_mean, label='RFM ARD each it', marker='o', linewidth=2, color='peru')
    plt.fill_between(list_n, nll_train_rfm_ARD_each_iter_mean - nll_train_rfm_ARD_each_iter_std, nll_train_rfm_ARD_each_iter_mean + nll_train_rfm_ARD_each_iter_std, alpha=0.2, color='peru')
    plt.xlabel('Number of training points n', fontsize=14, fontweight='bold')
    plt.ylabel('Train NLL', fontsize=14, fontweight='bold')
    plt.title(f'Train Negative Log-Likelihood vs Number of Training Points (d={dim})', fontsize=16, fontweight='bold')
    plt.xticks(fontsize=12)
    plt.yticks(fontsize=12)
    plt.legend()
    plt.grid(True, which="both", ls="--", linewidth=0.5)
    plt.savefig(fr'src\Fig\behave_over_iteration\\NLL_preproc_tr_norm\\{folder_save}\nll_train_d{dim}.png')
    plt.close()

    plt.figure(figsize=(12, 8))
    if bool_Laplacian:
        plt.plot(list_n, nll_gp_full_mean, label='GP Full', marker='o', linewidth=2, color='blue')
        plt.fill_between(list_n, nll_gp_full_mean - nll_gp_full_std, nll_gp_full_mean + nll_gp_full_std, alpha=0.2, color='blue')
    plt.plot(list_n, nll_gp_mean, label='GP', marker='o', linewidth=2, color='violet')
    plt.fill_between(list_n, nll_gp_mean - nll_gp_std, nll_gp_mean + nll_gp_std, alpha=0.2, color='violet')
    plt.plot(list_n, nll_rfm_ARD_mean, label='RFM ARD end', marker='o', linewidth=2, color='green')
    plt.fill_between(list_n, nll_rfm_ARD_mean - nll_rfm_ARD_std, nll_rfm_ARD_mean + nll_rfm_ARD_std, alpha=0.2, color='green')
    plt.plot(list_n, nll_rfm_mean, label='RFM no ARD', marker='o', linewidth=2, color='red')
    plt.fill_between(list_n, nll_rfm_mean - nll_rfm_std, nll_rfm_mean + nll_rfm_std, alpha=0.2, color='red')
    plt.plot(list_n, nll_rfm_ARD_each_iter_mean, label='RFM ARD each it', marker='o', linewidth=2, color='peru')
    plt.fill_between(list_n, nll_rfm_ARD_each_iter_mean - nll_rfm_ARD_each_iter_std, nll_rfm_ARD_each_iter_mean + nll_rfm_ARD_each_iter_std, alpha=0.2, color='peru')
    plt.xlabel('Number of training points n', fontsize=14, fontweight='bold')
    plt.ylabel('Test NLL', fontsize=14, fontweight='bold')
    plt.title(f'Test Negative Log-Likelihood vs Number of Training Points (d={dim})', fontsize=16, fontweight='bold')
    plt.xticks(fontsize=12)
    plt.yticks(fontsize=12)
    plt.legend()
    plt.grid(True, which="both", ls="--", linewidth=0.5)
    plt.savefig(fr'src\Fig\behave_over_iteration\\NLL_preproc_tr_norm\\{folder_save}\nll_test_d{dim}.png')
    plt.close()

