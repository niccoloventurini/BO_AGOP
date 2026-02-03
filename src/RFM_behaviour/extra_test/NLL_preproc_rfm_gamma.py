from utils import  create_synth_joint, K_mah, RFM, train_gp, get_gpy_model, toy_data, TorchStandardScaler, K_matern
import numpy as np
import matplotlib.pyplot as plt
import torch
import os
from torch.distributions import MultivariateNormal
import gpytorch

list_seed = [0, 1, 2, 3, 4]
T_gp = 250
# list_dim = [15,30]
# list_dim = [2,5,10,15]
# list_dim = [5,10,15,20]
list_dim = [10,15,30] # for toy data, since the function only depends on first 10 dimensions

list_n = [10,20,30,40,50,75,100,125,150,200,250,300,500,700,900,1000]
test_n = 500

# folder_save = f'NLL_M_sparse(d15_zeros_1_3_5_10)'
folder_save = f'NLL_toy_data'
dtype  = torch.float32

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")


def mask_mvn(mvn: MultivariateNormal, mask: torch.Tensor, jitter=1e-6) -> MultivariateNormal:
    """
    Returns a new MultivariateNormal containing only the indices where mask == True.
    Args:
        mvn (MultivariateNormal): The original multivariate normal distribution.
        mask (torch.Tensor): A boolean tensor indicating which indices to keep.
    Returns:
        MultivariateNormal: The masked multivariate normal distribution.
    """
    idx = mask.nonzero(as_tuple=False).squeeze(-1)  # get indices where mask is True

    mean = mvn.loc[idx]  # or mvn.mean[idx]
    cov = mvn.covariance_matrix[idx][:, idx]  # to select rows and columns corresponding to the good points
    cov = 0.5*(cov + cov.transpose(-1,-2))
    cov += jitter * torch.eye(cov.size(-1), dtype=cov.dtype, device=cov.device)  # add jitter for numerical stability

    return MultivariateNormal(mean, cov)


for dim in list_dim:

    list_rmse_test_rfm_ARD_gamma = []; list_nll_rfm_ARD_gamma = []; list_nll_train_rfm_ARD_gamma = []

    list_rmse_test_rfm_ARD_gamma_each_iter = []; list_nll_rfm_ARD_gamma_each_iter = []; list_nll_train_rfm_ARD_gamma_each_iter = []

    prev_data_dict = np.load(fr'src\RFM_behaviour\Data\\NLL_preproc_NO_tr\\{folder_save}\NLL_data_d{dim}.npz')
    prev_data_dict = dict(prev_data_dict)

    for seed in list_seed:
        torch.manual_seed(seed)
        np.random.seed(seed)
        
        for n in list_n:
            print(f"Seed {seed}, n={n}, dim={dim}")
            # create the train and test data outside the loop with the highest n, then just select the first n points for each n in list_n
            # X_train_rot_full, y_train_rot_full, X_test_rot, y_test_rot, M_true_rot, mu_te_rot, z_train_rot, z_test_rot = create_synth_joint(
            #     n=n, d=dim, m_test=test_n, gamma=1, var=1.0, rotate=True, seed=seed, force_zeros=None, kernel_type='Matern'#'MahalanobisLaplace'
            # )

            X_train_rot_full, y_train_rot_full, X_test_rot, y_test_rot = toy_data(n=n, d=dim, n_test=test_n, seed=seed)

            Xscaler = TorchStandardScaler()
            yscaler = TorchStandardScaler()

            X_train = Xscaler.fit_transform(torch.tensor(X_train_rot_full, dtype=torch.float64)).numpy()
            X_test = Xscaler.transform(torch.tensor(X_test_rot, dtype=torch.float64)).numpy()

            y_train = yscaler.fit_transform(torch.tensor(y_train_rot_full, dtype=torch.float64)).numpy()
            y_test = yscaler.transform(torch.tensor(y_test_rot, dtype=torch.float64)).numpy()

            # K_true_rot = K_mah(X1=X_train, X2=X_train, M=M_true_rot, gamma=1, var=1.0)  
            # K_true_rot = K_matern(X1=X_train, X2=X_train, M_=M_true_rot, gamma_=1, var_=1.0, nu=1.5, numpy_out=True)

            rfm_model_ARD_gamma_each_iter = RFM(
                            X_train=X_train, y_train=y_train.flatten(), T=3, gamma=1.0, eps=1e-3, lam=1e-3, ARD=True, each_iter=True, isotropic=True#, kernel_type='Matern'
                        )

            rfm_model_ARD_gamma_each_iter.fit(trace_norm=False)

            rfm_model_ARD_gamma = RFM(
                            X_train=X_train, y_train=y_train.flatten(), T=3, gamma=1.0, eps=1e-3, lam=1e-3, ARD=True, each_iter=False, isotropic=True#, kernel_type='Matern'
                        )

            rfm_model_ARD_gamma.fit(trace_norm=False)
            gp_rfm_ARD_gamma_each_iter, likelihood_rfm_ARD_gamma_each_iter = get_gpy_model(
                Xtr=X_train, ytr=y_train.flatten(), gamma_=rfm_model_ARD_gamma_each_iter.gamma, var_=1.0, no_noise=False, M_=rfm_model_ARD_gamma_each_iter.M_rfm, trace_norm=False, kernel_type='MahalanobisLaplace'#'Matern'
            )

            gp_rfm_ARD_gamma, likelihood_rfm_ARD_gamma = get_gpy_model(
                Xtr=X_train, ytr=y_train.flatten(), gamma_=rfm_model_ARD_gamma.gamma, var_=1.0, no_noise=False, M_=rfm_model_ARD_gamma.M_rfm, trace_norm=False, kernel_type='MahalanobisLaplace'#'Matern'
            )

            gp_rfm_ARD_gamma_each_iter = gp_rfm_ARD_gamma_each_iter.to(device); likelihood_rfm_ARD_gamma_each_iter = likelihood_rfm_ARD_gamma_each_iter.to(device)
            gp_rfm_ARD_gamma = gp_rfm_ARD_gamma.to(device); likelihood_rfm_ARD_gamma = likelihood_rfm_ARD_gamma.to(device)

            train_x = torch.tensor(X_train, dtype=dtype).to(device); train_y = torch.tensor(y_train.flatten(), dtype=dtype).to(device); test_x = torch.tensor(X_test,  dtype=dtype).to(device); test_y = torch.tensor(y_test.flatten(), dtype=dtype).to(device)
            print(f"Mean of train_y: {train_y.mean().item()}, std of train_y: {train_y.std().item()}")
            print(f"Mean of test_y: {test_y.mean().item()}, std of test_y: {test_y.std().item()}")

            gp_rfm_ARD_gamma_each_iter.eval(); likelihood_rfm_ARD_gamma_each_iter.eval(); gp_rfm_ARD_gamma.eval(); likelihood_rfm_ARD_gamma.eval()

            with torch.no_grad(), gpytorch.settings.fast_pred_var(False), gpytorch.settings.cholesky_jitter(1e-3):
                pred_rfm_ARD_gamma = likelihood_rfm_ARD_gamma(gp_rfm_ARD_gamma(test_x))
                pred_rfm_ARD_gamma_each_iter = likelihood_rfm_ARD_gamma_each_iter(gp_rfm_ARD_gamma_each_iter(test_x))

                pred_y_train_rfm_ARD_gamma = likelihood_rfm_ARD_gamma(gp_rfm_ARD_gamma(train_x))
                pred_y_train_rfm_ARD_gamma_each_iter = likelihood_rfm_ARD_gamma_each_iter(gp_rfm_ARD_gamma_each_iter(train_x))
                # check if there are any nan and count them
                nan_count = torch.isnan(pred_y_train_rfm_ARD_gamma_each_iter.stddev).sum().item()
                if nan_count > 0:
                    print(f"Warning: There are {nan_count} NaN values in pred_y_train_rfm_ARD_gamma_each_iter.stddev")
                    if nan_count > train_x.shape[0] *0.2:
                        assert False, "Too many NaN values in pred_y_train_rfm_ARD_gamma_each_iter.stddev, aborting."
                        
                    mask = ~torch.isnan(pred_y_train_rfm_ARD_gamma_each_iter.stddev)
                    # take out those points from everything, also the other predictions and train data
                    train_x = train_x[mask]; train_y = train_y[mask]
                    pred_y_train_rfm_ARD_gamma = mask_mvn(pred_y_train_rfm_ARD_gamma, mask)
                    pred_y_train_rfm_ARD_gamma_each_iter = mask_mvn(pred_y_train_rfm_ARD_gamma_each_iter, mask)
                
                nan_count_test = torch.isnan(pred_rfm_ARD_gamma_each_iter.stddev).sum().item()
                if nan_count_test > 0:
                    print(f"Warning: There are {nan_count_test} NaN values in pred_rfm_ARD_gamma_each_iter.stddev")
                    if nan_count_test > test_x.shape[0] *0.2:
                        assert False, "Too many NaN values in pred_rfm_ARD_gamma_each_iter.stddev, aborting."
                        
                    mask_test = ~torch.isnan(pred_rfm_ARD_gamma_each_iter.stddev)
                    test_x = test_x[mask_test]; test_y = test_y[mask_test]
                    pred_rfm_ARD_gamma = mask_mvn(pred_rfm_ARD_gamma, mask_test)
                    pred_rfm_ARD_gamma_each_iter = mask_mvn(pred_rfm_ARD_gamma_each_iter, mask_test)

            # unnormalize the predictions
            pred_rfm_ARD_gamma_mean_unnorm = yscaler.inverse_transform(pred_rfm_ARD_gamma.mean); pred_rfm_ARD_gamma_each_iter_mean_unnorm = yscaler.inverse_transform(pred_rfm_ARD_gamma_each_iter.mean); test_y_unnorm = yscaler.inverse_transform(test_y); train_y_unnorm = yscaler.inverse_transform(train_y)
            pred_y_train_rfm_ARD_gamma_unnorm = yscaler.inverse_transform(pred_y_train_rfm_ARD_gamma.mean); pred_y_train_rfm_ARD_gamma_each_iter_unnorm = yscaler.inverse_transform(pred_y_train_rfm_ARD_gamma_each_iter.mean)
            list_rmse_test_rfm_ARD_gamma_each_iter.append(torch.sqrt(torch.mean((pred_rfm_ARD_gamma_each_iter_mean_unnorm - test_y_unnorm)**2)).item()); list_rmse_test_rfm_ARD_gamma.append(torch.sqrt(torch.mean((pred_rfm_ARD_gamma_mean_unnorm - test_y_unnorm)**2)).item())
            
            with torch.no_grad(), gpytorch.settings.fast_pred_var(),  gpytorch.settings.cholesky_jitter(1e-3):
                # --- NMLL TRAIN, TEST ---
                pred_rfm_ARD_gamma_train_std = pred_y_train_rfm_ARD_gamma.stddev
                pred_rfm_ARD_gamma_train_std = yscaler.inverse_transform_std(pred_rfm_ARD_gamma_train_std)
                cov_mat_rfm_ARD_gamma_train = torch.diag_embed(pred_rfm_ARD_gamma_train_std ** 2)
                mvn_rfm_ARD_gamma_train = torch.distributions.MultivariateNormal(pred_y_train_rfm_ARD_gamma_unnorm, cov_mat_rfm_ARD_gamma_train)
                nll_rfm_ARD_gamma_train = -mvn_rfm_ARD_gamma_train.log_prob(train_y_unnorm) / train_y.shape[0]
                pred_rfm_ARD_gamma_test_std = pred_rfm_ARD_gamma.stddev
                pred_rfm_ARD_gamma_test_std = yscaler.inverse_transform_std(pred_rfm_ARD_gamma_test_std)
                cov_mat_rfm_ARD_gamma_test = torch.diag_embed(pred_rfm_ARD_gamma_test_std ** 2)
                mvn_rfm_ARD_gamma_test = torch.distributions.MultivariateNormal(pred_rfm_ARD_gamma_mean_unnorm, cov_mat_rfm_ARD_gamma_test)
                nll_rfm_ARD_gamma_test = -mvn_rfm_ARD_gamma_test.log_prob(test_y_unnorm) / test_y.shape[0]

                pred_rfm_ARD_gamma_each_iter_train_std = pred_y_train_rfm_ARD_gamma_each_iter.stddev
                pred_rfm_ARD_gamma_each_iter_train_std = yscaler.inverse_transform_std(pred_rfm_ARD_gamma_each_iter_train_std)
                cov_mat_rfm_ARD_gamma_each_iter_train = torch.diag_embed(pred_rfm_ARD_gamma_each_iter_train_std ** 2)
                mvn_rfm_ARD_gamma_each_iter_train = torch.distributions.MultivariateNormal(pred_y_train_rfm_ARD_gamma_each_iter_unnorm, cov_mat_rfm_ARD_gamma_each_iter_train)
                nll_rfm_ARD_gamma_each_iter_train = -mvn_rfm_ARD_gamma_each_iter_train.log_prob(train_y_unnorm) / train_y.shape[0]
                pred_rfm_ARD_gamma_each_iter_test_std = pred_rfm_ARD_gamma_each_iter.stddev
                pred_rfm_ARD_gamma_each_iter_test_std = yscaler.inverse_transform_std(pred_rfm_ARD_gamma_each_iter_test_std)
                cov_mat_rfm_ARD_gamma_each_iter_test = torch.diag_embed(pred_rfm_ARD_gamma_each_iter_test_std ** 2)
                mvn_rfm_ARD_gamma_each_iter_test = torch.distributions.MultivariateNormal(pred_rfm_ARD_gamma_each_iter_mean_unnorm, cov_mat_rfm_ARD_gamma_each_iter_test)
                nll_rfm_ARD_gamma_each_iter_test = -mvn_rfm_ARD_gamma_each_iter_test.log_prob(test_y_unnorm) / test_y.shape[0]

                list_nll_train_rfm_ARD_gamma.append(nll_rfm_ARD_gamma_train.item()); list_nll_train_rfm_ARD_gamma_each_iter.append(nll_rfm_ARD_gamma_each_iter_train.item())
                list_nll_rfm_ARD_gamma.append(nll_rfm_ARD_gamma_test.item()); list_nll_rfm_ARD_gamma_each_iter.append(nll_rfm_ARD_gamma_each_iter_test.item())

    nll_rfm_ARD_gamma_np = np.array(list_nll_rfm_ARD_gamma).reshape(len(list_seed), len(list_n)); nll_rfm_ARD_gamma_each_iter_np = np.array(list_nll_rfm_ARD_gamma_each_iter).reshape(len(list_seed), len(list_n))
    nll_rfm_ARD_gamma_mean = nll_rfm_ARD_gamma_np.mean(axis=0); nll_rfm_ARD_gamma_each_iter_mean = nll_rfm_ARD_gamma_each_iter_np.mean(axis=0)
    nll_rfm_ARD_gamma_std = nll_rfm_ARD_gamma_np.std(axis=0); nll_rfm_ARD_gamma_each_iter_std = nll_rfm_ARD_gamma_each_iter_np.std(axis=0)

    nll_train_rfm_ARD_gamma_np = np.array(list_nll_train_rfm_ARD_gamma).reshape(len(list_seed), len(list_n)); nll_train_rfm_ARD_gamma_each_iter_np = np.array(list_nll_train_rfm_ARD_gamma_each_iter).reshape(len(list_seed), len(list_n))
    nll_train_rfm_ARD_gamma_mean = nll_train_rfm_ARD_gamma_np.mean(axis=0); nll_train_rfm_ARD_gamma_each_iter_mean = nll_train_rfm_ARD_gamma_each_iter_np.mean(axis=0)
    nll_train_rfm_ARD_gamma_std = nll_train_rfm_ARD_gamma_np.std(axis=0); nll_train_rfm_ARD_gamma_each_iter_std = nll_train_rfm_ARD_gamma_each_iter_np.std(axis=0)

    rmse_test_rfm_ARD_gamma_np = np.array(list_rmse_test_rfm_ARD_gamma).reshape(len(list_seed), len(list_n)); rmse_test_rfm_ARD_gamma_each_iter_np = np.array(list_rmse_test_rfm_ARD_gamma_each_iter).reshape(len(list_seed), len(list_n))
    rmse_test_rfm_ARD_gamma_mean = rmse_test_rfm_ARD_gamma_np.mean(axis=0); rmse_test_rfm_ARD_gamma_each_iter_mean = rmse_test_rfm_ARD_gamma_each_iter_np.mean(axis=0)
    rmse_test_rfm_ARD_gamma_std = rmse_test_rfm_ARD_gamma_np.std(axis=0); rmse_test_rfm_ARD_gamma_each_iter_std = rmse_test_rfm_ARD_gamma_each_iter_np.std(axis=0)
    
    # add the new results to the previous ones loaded from file
    prev_data_dict['rmse_test_rfm_ARD_gamma_np'] = rmse_test_rfm_ARD_gamma_np
    prev_data_dict['rmse_test_rfm_ARD_each_iter_gamma_np'] = rmse_test_rfm_ARD_gamma_each_iter_np
    prev_data_dict['nll_rfm_ARD_gamma_np'] = nll_rfm_ARD_gamma_np
    prev_data_dict['nll_rfm_ARD_each_iter_gamma_np'] = nll_rfm_ARD_gamma_each_iter_np
    prev_data_dict['nll_train_rfm_ARD_gamma_np'] = nll_train_rfm_ARD_gamma_np
    prev_data_dict['nll_train_rfm_ARD_each_iter_gamma_np'] = nll_train_rfm_ARD_gamma_each_iter_np

    np.savez_compressed(fr'src\RFM_behaviour\Data\\NLL_preproc_NO_tr\\{folder_save}\NLL_data_d{dim}_update.npz', **prev_data_dict)
    
    rmse_test_gp_full = prev_data_dict['rmse_test_gp_full_np']; rmse_test_gp_full_mean = rmse_test_gp_full.mean(axis=0); rmse_test_gp_full_std = rmse_test_gp_full.std(axis=0)
    rmse_test_gp = prev_data_dict['rmse_test_gp_np']; rmse_test_gp_mean = rmse_test_gp.mean(axis=0); rmse_test_gp_std = rmse_test_gp.std(axis=0)
    rmse_test_rfm_ARD_mean = prev_data_dict['rmse_test_rfm_ARD_np']; rmse_test_rfm_ARD_mean = rmse_test_rfm_ARD_mean.mean(axis=0); rmse_test_rfm_ARD_std = rmse_test_rfm_ARD_mean.std(axis=0)
    rmse_test_rfm_mean = prev_data_dict['rmse_test_rfm_np']; rmse_test_rfm_mean = rmse_test_rfm_mean.mean(axis=0); rmse_test_rfm_std = rmse_test_rfm_mean.std(axis=0)
    rmse_test_rfm_ARD_each_iter_mean = prev_data_dict['rmse_test_rfm_ARD_each_iter_np']; rmse_test_rfm_ARD_each_iter_mean = rmse_test_rfm_ARD_each_iter_mean.mean(axis=0); rmse_test_rfm_ARD_each_iter_std = rmse_test_rfm_ARD_each_iter_mean.std(axis=0)
    # rmse_realK = prev_data_dict['rmse_test_realK_allseeds'].reshape(len(list_seed), len(list_n)); rmse_test_realK_mean = rmse_realK.mean(axis=0); rmse_test_realK_std = rmse_realK.std(axis=0)
    nll_train_gp_full = prev_data_dict['nll_train_gp_full_np']; nll_train_gp_full_mean = nll_train_gp_full.mean(axis=0); nll_train_gp_full_std = nll_train_gp_full.std(axis=0)
    nll_train_gp = prev_data_dict['nll_train_gp_np']; nll_train_gp_mean = nll_train_gp.mean(axis=0); nll_train_gp_std = nll_train_gp.std(axis=0)
    nll_train_rfm_ARD_mean = prev_data_dict['nll_train_rfm_ARD_np']; nll_train_rfm_ARD_mean = nll_train_rfm_ARD_mean.mean(axis=0); nll_train_rfm_ARD_std = nll_train_rfm_ARD_mean.std(axis=0)
    nll_train_rfm_mean = prev_data_dict['nll_train_rfm_np']; nll_train_rfm_mean = nll_train_rfm_mean.mean(axis=0); nll_train_rfm_std = nll_train_rfm_mean.std(axis=0)
    nll_train_rfm_ARD_each_iter_mean = prev_data_dict['nll_train_rfm_ARD_each_iter_np']; nll_train_rfm_ARD_each_iter_mean = nll_train_rfm_ARD_each_iter_mean.mean(axis=0); nll_train_rfm_ARD_each_iter_std = nll_train_rfm_ARD_each_iter_mean.std(axis=0)
    nll_rfm_ARD_mean = prev_data_dict['nll_train_rfm_ARD_np']; nll_rfm_ARD_mean = nll_rfm_ARD_mean.mean(axis=0); nll_rfm_ARD_std = nll_rfm_ARD_mean.std(axis=0)
    nll_rfm_mean = prev_data_dict['nll_train_rfm_np']; nll_rfm_mean = nll_rfm_mean.mean(axis=0); nll_rfm_std = nll_rfm_mean.std(axis=0)
    nll_gp = prev_data_dict['nll_train_gp_np']; nll_gp_mean = nll_gp.mean(axis=0); nll_gp_std = nll_gp.std(axis=0)
    nll_rfm_ARD_each_iter = prev_data_dict['nll_train_rfm_ARD_each_iter_np']; nll_rfm_ARD_each_iter_mean = nll_rfm_ARD_each_iter.mean(axis=0); nll_rfm_ARD_each_iter_std = nll_rfm_ARD_each_iter.std(axis=0)
    nll_gp_full = prev_data_dict['nll_train_gp_full_np']; nll_gp_full_mean = nll_gp_full.mean(axis=0); nll_gp_full_std = nll_gp_full.std(axis=0)

    plt.figure(figsize=(12, 8))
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
    # plt.plot(list_n, rmse_test_realK_mean, label='Real K', marker='o', linestyle='--', linewidth=2, color='black')
    # plt.fill_between(list_n, rmse_test_realK_mean - rmse_test_realK_std, rmse_test_realK_mean + rmse_test_realK_std, alpha=0.2, color='black')
    plt.plot(list_n, rmse_test_rfm_ARD_gamma_mean, label=r'RFM ARD end $\gamma$', marker='o', linewidth=2, color='orange')
    plt.fill_between(list_n, rmse_test_rfm_ARD_gamma_mean - rmse_test_rfm_ARD_gamma_std, rmse_test_rfm_ARD_gamma_mean + rmse_test_rfm_ARD_gamma_std, alpha=0.2, color='orange')
    plt.plot(list_n, rmse_test_rfm_ARD_gamma_each_iter_mean, label=r'RFM ARD each it $\gamma$', marker='o', linewidth=2, color='brown')
    plt.fill_between(list_n, rmse_test_rfm_ARD_gamma_each_iter_mean - rmse_test_rfm_ARD_gamma_each_iter_std, rmse_test_rfm_ARD_gamma_each_iter_mean + rmse_test_rfm_ARD_gamma_each_iter_std, alpha=0.2, color='brown')
    plt.xlabel('Number of training points n', fontsize=14, fontweight='bold')
    plt.ylabel('RMSE', fontsize=14, fontweight='bold')
    plt.title(f'RMSE vs Number of Training Points (d={dim})', fontsize=16, fontweight='bold')
    plt.xticks(fontsize=12)
    plt.yticks(fontsize=12)
    plt.yscale('log')
    plt.legend()
    plt.grid(True, which="both", ls="--", linewidth=0.5)
    plt.savefig(fr'src\Fig\behave_over_iteration\\NLL_preproc_NO_tr\\{folder_save}\rmse_d{dim}_update.png')
    plt.close()

    plt.figure(figsize=(12, 8))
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
    plt.plot(list_n, nll_train_rfm_ARD_gamma_mean, label=r'RFM ARD end $\gamma$', marker='o', linewidth=2, color='orange')
    plt.fill_between(list_n, nll_train_rfm_ARD_gamma_mean - nll_train_rfm_ARD_gamma_std, nll_train_rfm_ARD_gamma_mean + nll_train_rfm_ARD_gamma_std, alpha=0.2, color='orange')
    plt.plot(list_n, nll_train_rfm_ARD_gamma_each_iter_mean, label=r'RFM ARD each it $\gamma$', marker='o', linewidth=2, color='brown')
    plt.fill_between(list_n, nll_train_rfm_ARD_gamma_each_iter_mean - nll_train_rfm_ARD_gamma_each_iter_std, nll_train_rfm_ARD_gamma_each_iter_mean + nll_train_rfm_ARD_gamma_each_iter_std, alpha=0.2, color='brown')
    plt.xlabel('Number of training points n', fontsize=14, fontweight='bold')
    plt.ylabel('Train NLL', fontsize=14, fontweight='bold')
    plt.title(f'Train Negative Log-Likelihood vs Number of Training Points (d={dim})', fontsize=16, fontweight='bold')
    plt.xticks(fontsize=12)
    plt.yticks(fontsize=12)
    plt.legend()
    plt.grid(True, which="both", ls="--", linewidth=0.5)
    plt.savefig(fr'src\Fig\behave_over_iteration\\NLL_preproc_NO_tr\\{folder_save}\nll_train_d{dim}_update.png')
    plt.close()

    plt.figure(figsize=(12, 8))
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
    plt.plot(list_n, nll_rfm_ARD_gamma_mean, label=r'RFM ARD end $\gamma$', marker='o', linewidth=2, color='orange')
    plt.fill_between(list_n, nll_rfm_ARD_gamma_mean - nll_rfm_ARD_gamma_std, nll_rfm_ARD_gamma_mean + nll_rfm_ARD_gamma_std, alpha=0.2, color='orange')
    plt.plot(list_n, nll_rfm_ARD_gamma_each_iter_mean, label=r'RFM ARD each it $\gamma$', marker='o', linewidth=2, color='brown')
    plt.fill_between(list_n, nll_rfm_ARD_gamma_each_iter_mean - nll_rfm_ARD_gamma_each_iter_std, nll_rfm_ARD_gamma_each_iter_mean + nll_rfm_ARD_gamma_each_iter_std, alpha=0.2, color='brown')
    plt.xlabel('Number of training points n', fontsize=14, fontweight='bold')
    plt.ylabel('Test NLL', fontsize=14, fontweight='bold')
    plt.title(f'Test Negative Log-Likelihood vs Number of Training Points (d={dim})', fontsize=16, fontweight='bold')
    plt.xticks(fontsize=12)
    plt.yticks(fontsize=12)
    plt.legend()
    plt.grid(True, which="both", ls="--", linewidth=0.5)
    plt.savefig(fr'src\Fig\behave_over_iteration\\NLL_preproc_NO_tr\\{folder_save}\nll_test_d{dim}_update.png')
    plt.close()

