from utils import  create_synth_joint, train_gp, toy_data, TorchStandardScaler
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
list_dim = [10,15,30,50] # for toy data, since the function only depends on first 10 dimensions

list_n = [20,30,40,50,75,100,125,150,200,250,300,500,700,900,1000]
test_n = 500

bool_Laplacian = False # NOT CHANGE THIS

bool_toy_data = True

bool_isotropic = False # RELATED TO THE DATA GENERATIOON

folder_save = f'NLL_toy_data_Matern'
dtype  = torch.float32

if bool_Laplacian:
    kernel_type = 'MahalanobisLaplace'
else:
    kernel_type = 'Matern'

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")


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

    list_rmse_test_rfm_gp_anis = []; list_nll_gp_anis = []; list_nll_train_gp_anis = []

    prev_data_dict = np.load(fr'src\RFM_behaviour\Data\\NLL_preproc_tr_norm\\{folder_save}\NLL_data_d{dim}.npz')
    prev_data_dict = dict(prev_data_dict)
    print(prev_data_dict['list_n'])

    for seed in list_seed:
        torch.manual_seed(seed)
        np.random.seed(seed)
        
        for n in list_n:
            if bool_toy_data:
                X_train_rot_full, y_train_rot_full, X_test_rot, y_test_rot = toy_data(n=n, d=dim, n_test=test_n, seed=seed)
                print(f"Generated toy data with n={n}, dim={dim}, seed={seed}")
            else:
                # create the train and test data outside the loop with the highest n, then just select the first n points for each n in list_n
                X_train_rot_full, y_train_rot_full, X_test_rot, y_test_rot, M_true_rot, mu_te_rot, z_train_rot, z_test_rot = create_synth_joint(
                    n=n, d=dim, m_test=test_n, gamma=1, var=1.0, rotate=True, seed=seed, force_zeros=None, kernel_type=kernel_type, isotropic=bool_isotropic
                )
                print(f"Generated syntetic data with n={n}, dim={dim}, seed={seed}, kernel={kernel_type}")

            
            Xscaler = TorchStandardScaler()
            yscaler = TorchStandardScaler()

            X_train = Xscaler.fit_transform(torch.tensor(X_train_rot_full, dtype=dtype)).numpy()
            X_test = Xscaler.transform(torch.tensor(X_test_rot, dtype=dtype)).numpy()

            y_train = yscaler.fit_transform(torch.tensor(y_train_rot_full, dtype=dtype)).numpy()
            y_test = yscaler.transform(torch.tensor(y_test_rot, dtype=dtype)).numpy()

            model_gp_ani, likelihood_gp_ani, K_gp_ani, _, M_gp_ani, gamma_gp_ani, _, _, _, _, _ = train_gp(
                T=250, X_train=torch.tensor(X_train, dtype=dtype), y_train=torch.tensor(y_train, dtype=dtype), trace_norm=True, kernel_type=kernel_type, anisotropic=True
            )
            model_gp_ani = model_gp_ani.to(device); likelihood_gp_ani = likelihood_gp_ani.to(device)

            train_x = torch.tensor(X_train, dtype=dtype).to(device); train_y = torch.tensor(y_train.flatten(), dtype=dtype).to(device); test_x = torch.tensor(X_test,  dtype=dtype).to(device); test_y = torch.tensor(y_test.flatten(), dtype=dtype).to(device)
            
            model_gp_ani.eval(); likelihood_gp_ani.eval()

            with torch.no_grad(), gpytorch.settings.fast_pred_var(False), gpytorch.settings.cholesky_jitter(1e-3):
                pred_gp_ani = likelihood_gp_ani(model_gp_ani(test_x))

                pred_y_train_gp_ani = likelihood_gp_ani(model_gp_ani(train_x))

            # unnormalize the predictions
            pred_gp_ani_mean_unnorm = yscaler.inverse_transform(pred_gp_ani.mean); pred_y_train_gp_ani_mean_unnorm = yscaler.inverse_transform(pred_y_train_gp_ani.mean); test_y_unnorm = yscaler.inverse_transform(test_y); train_y_unnorm = yscaler.inverse_transform(train_y)
            list_rmse_test_rfm_gp_anis.append(torch.sqrt(torch.mean((pred_gp_ani_mean_unnorm - test_y_unnorm)**2)).item())
            
            with torch.no_grad(), gpytorch.settings.fast_pred_var(),  gpytorch.settings.cholesky_jitter(1e-3):
                # --- NMLL TRAIN, TEST ---
                pred_gp_ani_train_std =  pred_y_train_gp_ani.stddev
                pred_gp_ani_train_std = yscaler.inverse_transform_std(pred_gp_ani_train_std)
                cov_mat_pred_gp_ani_train = torch.diag_embed(pred_gp_ani_train_std ** 2); 
                mvn_gp_ani_train = torch.distributions.MultivariateNormal(pred_y_train_gp_ani_mean_unnorm, cov_mat_pred_gp_ani_train)
                nll_gp_ani_train = -mvn_gp_ani_train.log_prob(train_y_unnorm) / train_y.shape[0]
                pred_gp_ani_test_std = pred_gp_ani.stddev
                pred_gp_ani_test_std = yscaler.inverse_transform_std(pred_gp_ani_test_std)
                cov_mat_gp_ani_test = torch.diag_embed(pred_gp_ani_test_std ** 2)
                mvn_gp_ani_test = torch.distributions.MultivariateNormal(pred_gp_ani_mean_unnorm, cov_mat_gp_ani_test)
                nll_gp_ani_test = -mvn_gp_ani_test.log_prob(test_y_unnorm) / test_y.shape[0]

                list_nll_train_gp_anis.append(nll_gp_ani_train.item()); list_nll_gp_anis.append(nll_gp_ani_test.item())

    nll_gp_ani_np = np.array(list_nll_gp_anis).reshape(len(list_seed), len(list_n)); nll_train_gp_ani_np = np.array(list_nll_train_gp_anis).reshape(len(list_seed), len(list_n))
    nll_gp_ani_mean = nll_gp_ani_np.mean(axis=0); nll_train_gp_ani_mean = nll_train_gp_ani_np.mean(axis=0)
    nll_gp_ani_std = nll_gp_ani_np.std(axis=0); nll_train_gp_ani_std = nll_train_gp_ani_np.std(axis=0)
    
    rmse_test_gp_ani_np = np.array(list_rmse_test_rfm_gp_anis).reshape(len(list_seed), len(list_n))
    rmse_test_gp_ani_mean = rmse_test_gp_ani_np.mean(axis=0)
    rmse_test_gp_ani_std = rmse_test_gp_ani_np.std(axis=0)

    # add the new results to the previous ones loaded from file
    prev_data_dict['rmse_test_gp_ani_np'] = rmse_test_gp_ani_np
    prev_data_dict['nll_gp_ani_np'] = nll_gp_ani_np
    prev_data_dict['nll_train_gp_ani_np'] = nll_train_gp_ani_np
    
    np.savez(fr'src\RFM_behaviour\Data\\NLL_preproc_tr_norm\\{folder_save}\NLL_data_d{dim}_GP_update_anis.npz', **prev_data_dict)
    
    rmse_test_gp = prev_data_dict['rmse_test_gp_np']; rmse_test_gp_mean = rmse_test_gp.mean(axis=0); rmse_test_gp_std = rmse_test_gp.std(axis=0)
    rmse_test_rfm_ARD_mean = prev_data_dict['rmse_test_rfm_ARD_np']; rmse_test_rfm_ARD_mean = rmse_test_rfm_ARD_mean.mean(axis=0); rmse_test_rfm_ARD_std = rmse_test_rfm_ARD_mean.std(axis=0)
    rmse_test_rfm_mean = prev_data_dict['rmse_test_rfm_np']; rmse_test_rfm_mean = rmse_test_rfm_mean.mean(axis=0); rmse_test_rfm_std = rmse_test_rfm_mean.std(axis=0)
    rmse_test_rfm_ARD_each_iter_mean = prev_data_dict['rmse_test_rfm_ARD_each_iter_np']; rmse_test_rfm_ARD_each_iter_mean = rmse_test_rfm_ARD_each_iter_mean.mean(axis=0); rmse_test_rfm_ARD_each_iter_std = rmse_test_rfm_ARD_each_iter_mean.std(axis=0)
    if not bool_toy_data:
        rmse_realK = prev_data_dict['rmse_test_realK_allseeds'].reshape(len(list_seed), len(list_n)); rmse_test_realK_mean = rmse_realK.mean(axis=0); rmse_test_realK_std = rmse_realK.std(axis=0)
    nll_train_gp = prev_data_dict['nll_train_gp_np']; nll_train_gp_mean = nll_train_gp.mean(axis=0); nll_train_gp_std = nll_train_gp.std(axis=0)
    nll_train_rfm_ARD_mean = prev_data_dict['nll_train_rfm_ARD_np']; nll_train_rfm_ARD_mean = nll_train_rfm_ARD_mean.mean(axis=0); nll_train_rfm_ARD_std = nll_train_rfm_ARD_mean.std(axis=0)
    nll_train_rfm_mean = prev_data_dict['nll_train_rfm_np']; nll_train_rfm_mean = nll_train_rfm_mean.mean(axis=0); nll_train_rfm_std = nll_train_rfm_mean.std(axis=0)
    nll_train_rfm_ARD_each_iter_mean = prev_data_dict['nll_train_rfm_ARD_each_iter_np']; nll_train_rfm_ARD_each_iter_mean = nll_train_rfm_ARD_each_iter_mean.mean(axis=0); nll_train_rfm_ARD_each_iter_std = nll_train_rfm_ARD_each_iter_mean.std(axis=0)
    nll_rfm_ARD_mean = prev_data_dict['nll_train_rfm_ARD_np']; nll_rfm_ARD_mean = nll_rfm_ARD_mean.mean(axis=0); nll_rfm_ARD_std = nll_rfm_ARD_mean.std(axis=0)
    nll_rfm_mean = prev_data_dict['nll_train_rfm_np']; nll_rfm_mean = nll_rfm_mean.mean(axis=0); nll_rfm_std = nll_rfm_mean.std(axis=0)
    nll_gp = prev_data_dict['nll_train_gp_np']; nll_gp_mean = nll_gp.mean(axis=0); nll_gp_std = nll_gp.std(axis=0)
    nll_rfm_ARD_each_iter = prev_data_dict['nll_train_rfm_ARD_each_iter_np']; nll_rfm_ARD_each_iter_mean = nll_rfm_ARD_each_iter.mean(axis=0); nll_rfm_ARD_each_iter_std = nll_rfm_ARD_each_iter.std(axis=0)
    
    plt.figure(figsize=(12, 8))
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
    plt.plot(list_n, rmse_test_gp_ani_mean, label=r'GP-anis', marker='o', linewidth=2, color='orange')
    plt.fill_between(list_n, rmse_test_gp_ani_mean - rmse_test_gp_ani_std, rmse_test_gp_ani_mean + rmse_test_gp_ani_std, alpha=0.2, color='orange')
    plt.xlabel('Number of training points n', fontsize=14, fontweight='bold')
    plt.ylabel('RMSE', fontsize=14, fontweight='bold')
    plt.title(f'RMSE vs Number of Training Points (d={dim})', fontsize=16, fontweight='bold')
    plt.xticks(fontsize=12)
    plt.yticks(fontsize=12)
    plt.yscale('log')
    plt.legend()
    plt.grid(True, which="both", ls="--", linewidth=0.5)
    plt.savefig(fr'src\Fig\behave_over_iteration\\NLL_preproc_tr_norm\\{folder_save}\rmse_d{dim}_GP_update_anis.png')
    plt.close()

    plt.figure(figsize=(12, 8))
    plt.plot(list_n, nll_train_gp_mean, label='GP', marker='o', linewidth=2, color='violet')
    plt.fill_between(list_n, nll_train_gp_mean - nll_train_gp_std, nll_train_gp_mean + nll_train_gp_std, alpha=0.2, color='violet')
    plt.plot(list_n, nll_train_rfm_ARD_mean, label='RFM ARD end', marker='o', linewidth=2, color='green')
    plt.fill_between(list_n, nll_train_rfm_ARD_mean - nll_train_rfm_ARD_std, nll_train_rfm_ARD_mean + nll_train_rfm_ARD_std, alpha=0.2, color='green')
    plt.plot(list_n, nll_train_rfm_mean, label='RFM no ARD', marker='o', linewidth=2, color='red')
    plt.fill_between(list_n, nll_train_rfm_mean - nll_train_rfm_std, nll_train_rfm_mean + nll_train_rfm_std, alpha=0.2, color='red')
    plt.plot(list_n, nll_train_rfm_ARD_each_iter_mean, label='RFM ARD each it', marker='o', linewidth=2, color='peru')
    plt.fill_between(list_n, nll_train_rfm_ARD_each_iter_mean - nll_train_rfm_ARD_each_iter_std, nll_train_rfm_ARD_each_iter_mean + nll_train_rfm_ARD_each_iter_std, alpha=0.2, color='peru')
    plt.plot(list_n, nll_train_gp_ani_mean, label=r'GP-anis', marker='o', linewidth=2, color='orange')
    plt.fill_between(list_n, nll_train_gp_ani_mean - nll_train_gp_ani_std, nll_train_gp_ani_mean + nll_train_gp_ani_std, alpha=0.2, color='orange')
    plt.xlabel('Number of training points n', fontsize=14, fontweight='bold')
    plt.ylabel('Train NLL', fontsize=14, fontweight='bold')
    plt.title(f'Train Negative Log-Likelihood vs Number of Training Points (d={dim})', fontsize=16, fontweight='bold')
    plt.xticks(fontsize=12)
    plt.yticks(fontsize=12)
    plt.legend()
    plt.grid(True, which="both", ls="--", linewidth=0.5)
    plt.savefig(fr'src\Fig\behave_over_iteration\\NLL_preproc_tr_norm\\{folder_save}\nll_train_d{dim}_GP_update_anis.png')
    plt.close()

    plt.figure(figsize=(12, 8))
    plt.plot(list_n, nll_gp_mean, label='GP', marker='o', linewidth=2, color='violet')
    plt.fill_between(list_n, nll_gp_mean - nll_gp_std, nll_gp_mean + nll_gp_std, alpha=0.2, color='violet')
    plt.plot(list_n, nll_rfm_ARD_mean, label='RFM ARD end', marker='o', linewidth=2, color='green')
    plt.fill_between(list_n, nll_rfm_ARD_mean - nll_rfm_ARD_std, nll_rfm_ARD_mean + nll_rfm_ARD_std, alpha=0.2, color='green')
    plt.plot(list_n, nll_rfm_mean, label='RFM no ARD', marker='o', linewidth=2, color='red')
    plt.fill_between(list_n, nll_rfm_mean - nll_rfm_std, nll_rfm_mean + nll_rfm_std, alpha=0.2, color='red')
    plt.plot(list_n, nll_rfm_ARD_each_iter_mean, label='RFM ARD each it', marker='o', linewidth=2, color='peru')
    plt.fill_between(list_n, nll_rfm_ARD_each_iter_mean - nll_rfm_ARD_each_iter_std, nll_rfm_ARD_each_iter_mean + nll_rfm_ARD_each_iter_std, alpha=0.2, color='peru')
    plt.plot(list_n, nll_gp_ani_mean, label=r'GP-anis', marker='o', linewidth=2, color='orange')
    plt.fill_between(list_n, nll_gp_ani_mean - nll_gp_ani_std, nll_gp_ani_mean + nll_gp_ani_std, alpha=0.2, color='orange')
    plt.xlabel('Number of training points n', fontsize=14, fontweight='bold')
    plt.ylabel('Test NLL', fontsize=14, fontweight='bold')
    plt.title(f'Test Negative Log-Likelihood vs Number of Training Points (d={dim})', fontsize=16, fontweight='bold')
    plt.xticks(fontsize=12)
    plt.yticks(fontsize=12)
    plt.legend()
    plt.grid(True, which="both", ls="--", linewidth=0.5)
    plt.savefig(fr'src\Fig\behave_over_iteration\\NLL_preproc_tr_norm\\{folder_save}\nll_test_d{dim}_GP_update_anis.png')
    plt.close()

