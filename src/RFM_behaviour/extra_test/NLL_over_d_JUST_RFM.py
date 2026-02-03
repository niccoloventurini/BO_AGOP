from utils import  create_synth_joint, K_mah, kernel_alignment_centered, RFM, kernel_alignment_yy_centered, train_gp, compute_kl_divergence, get_gpy_model
import numpy as np
import matplotlib.pyplot as plt
import torch
import os
import gpytorch

list_seed = [0, 1, 2, 3, 4]
T_gp = 250
list_dim = [5,10,15,20,30]#,50]#,70,100,120]

test_n = 500

folder_save = f'NLL_over_d_JUST_RFM'

dtype  = torch.float32

forcing_zeros = False  # whether to force zeros in M_true

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

if not os.path.exists(fr'src\Fig\behave_over_iteration\{folder_save}'):
    os.makedirs(fr'src\Fig\behave_over_iteration\{folder_save}')
else:
    input(f"Folder src\Fig\behave_over_iteration\{folder_save} already exists. Press Enter to continue and overwrite, or Ctrl+C to abort.")
if not os.path.exists(fr'src\RFM_behaviour\Data\{folder_save}'):
    os.makedirs(fr'src\RFM_behaviour\Data\{folder_save}')
else:
    input(f"Folder src\RFM_behaviour\Data\{folder_save} already exists. Press Enter to continue and overwrite, or Ctrl+C to abort.")


list_rmse_test_rfm = []; list_nlpd_rfm = []; list_nlpd_train_rfm = []; list_coverage_rfm = []; list_nll_rfm = []; list_nll_train_rfm = []

list_rmse_test_rfm_ARD = []; list_nlpd_rfm_ARD = []; list_nlpd_train_rfm_ARD = []; list_coverage_rfm_ARD = []; list_nll_rfm_ARD = []; list_nll_train_rfm_ARD = []

list_rmse_test_rfm_ARD_each_iter = []; list_nlpd_rfm_ARD_each_iter = []; list_nlpd_train_rfm_ARD_each_iter = []; list_coverage_rfm_ARD_each_iter = []; list_nll_rfm_ARD_each_iter = []; list_nll_train_rfm_ARD_each_iter = []

rmse_test_realK_allseeds = []

for dim in list_dim:
    for seed in list_seed:
        torch.manual_seed(seed)
        np.random.seed(seed)
        
        n = 20*dim  # maximum n for the current dimension

        if forcing_zeros:
            div = dim/5
            print(f"div: {div}")
            np.random.seed(0)
            # create a list with div unique random integers between 0 and 19
            random_indices = np.random.choice(dim, size=int(div), replace=False).tolist()
            print(f"random indices: {random_indices}") 
        else:
            random_indices = None

        print(f"Seed {seed}, n={n}, dim={dim}")
        # create the train and test data outside the    loop with the highest n, then just select the first n points for each n in list_n
        X_train_rot_full, y_train_rot_full, X_test_rot, y_test_rot, M_true_rot, mu_te_rot, z_train_rot, z_test_rot = create_synth_joint(
            n=n, d=dim, m_test=test_n, gamma=1, var=1.0, rotate=True, seed=seed, force_zeros=random_indices
        )

        # print("M_true_rot :", torch.tensor(M_true_rot, dtype=dtype))

        K_true_rot = K_mah(X1=X_train_rot_full, X2=X_train_rot_full, M=M_true_rot, gamma=1, var=1.0)  

        X_train = X_train_rot_full
        y_train = y_train_rot_full

        rfm_model = RFM(
                        X_train=X_train, y_train=y_train.flatten(), T=3, norm_control=False, gamma=1.0, eps=1e-3, lam=1e-3, K_true=None, baseline=False, ARD=False, alignf=False, y_train_full=None, each_iter=False, M_true=M_true_rot
                    )

        rfm_model.fit()

        rfm_model_ARD_each_iter = RFM(
                        X_train=X_train, y_train=y_train.flatten(), T=3, norm_control=False, gamma=1.0, eps=1e-3, lam=1e-3, K_true=None, baseline=False, ARD=True, alignf=False, y_train_full=None, each_iter=True, M_true=None
                    )

        rfm_model_ARD_each_iter.fit()

        rfm_model_ARD = RFM(
                        X_train=X_train, y_train=y_train.flatten(), T=3, norm_control=False, gamma=1.0, eps=1e-3, lam=1e-3, K_true=None, baseline=False, ARD=True, alignf=False, y_train_full=None, each_iter=False, M_true=None
                    )

        rfm_model_ARD.fit()

        gp_rfm_ARD_each_iter, likelihood_rfm_ARD_each_iter = get_gpy_model(
            Xtr=X_train, ytr=y_train.flatten(), gamma_=rfm_model_ARD_each_iter.gamma, var_=1.0, no_noise=False, M_=rfm_model_ARD_each_iter.M_rfm, kernel_type='MahalanobisLaplace'
        )

        gp_rfm_ARD, likelihood_rfm_ARD = get_gpy_model(
            Xtr=X_train, ytr=y_train.flatten(), gamma_=rfm_model_ARD.gamma, var_=1.0, no_noise=False, M_=rfm_model_ARD.M_rfm, kernel_type='MahalanobisLaplace'
        )

        gp_rfm, likelihood_rfm = get_gpy_model(
            Xtr=X_train, ytr=y_train.flatten(), gamma_=rfm_model.gamma, var_=1.0, no_noise=False, M_=rfm_model.M_rfm, kernel_type='MahalanobisLaplace'
        )

        gp_rfm_ARD_each_iter = gp_rfm_ARD_each_iter.to(device); likelihood_rfm_ARD_each_iter = likelihood_rfm_ARD_each_iter.to(device)
        gp_rfm_ARD = gp_rfm_ARD.to(device); likelihood_rfm_ARD = likelihood_rfm_ARD.to(device)
        gp_rfm = gp_rfm.to(device); likelihood_rfm = likelihood_rfm.to(device)

        train_x = torch.tensor(X_train_rot_full, dtype=dtype).to(device); train_y = torch.tensor(y_train_rot_full.flatten(), dtype=dtype).to(device); test_x = torch.tensor(X_test_rot,  dtype=dtype).to(device); test_y = torch.tensor(y_test_rot.flatten(), dtype=dtype).to(device)

        gp_rfm.eval(); likelihood_rfm.eval(); gp_rfm_ARD.eval(); likelihood_rfm_ARD.eval(); gp_rfm_ARD_each_iter.eval(); likelihood_rfm_ARD_each_iter.eval()

        with torch.no_grad(), gpytorch.settings.fast_pred_var():
            pred_rfm = likelihood_rfm(gp_rfm(test_x))
            pred_rfm_ARD = likelihood_rfm_ARD(gp_rfm_ARD(test_x))
            pred_rfm_ARD_each_iter = likelihood_rfm_ARD_each_iter(gp_rfm_ARD_each_iter(test_x))
            
        list_rmse_test_rfm_ARD_each_iter.append(torch.sqrt(torch.mean((pred_rfm_ARD_each_iter.mean - test_y)**2)).item())
        list_rmse_test_rfm_ARD.append(torch.sqrt(torch.mean((pred_rfm_ARD.mean - test_y)**2)).item())
        list_rmse_test_rfm.append(torch.sqrt(torch.mean((pred_rfm.mean - test_y)**2)).item())
        # add the rmse of the real gp model on test data
        I_n = np.eye(n)
        lam = 1e-3
        K_tetr = K_mah(X1=X_test_rot, X2=X_train, M=M_true_rot, gamma=1, var=1.0)
        L = np.linalg.cholesky(K_true_rot + lam*I_n + 1e-6*I_n) # add small jitter for numerical stability
        w = np.linalg.solve(L, y_train.flatten())
        alpha = np.linalg.solve(L.T, w) # shape (n,)
        y_rfm = K_tetr @ alpha
        rmse_rfm = np.sqrt(np.mean((y_test_rot.flatten() - y_rfm)**2))
        rmse_test_realK_allseeds.append(rmse_rfm)
        
        with torch.no_grad(), gpytorch.settings.fast_pred_var(),  gpytorch.settings.cholesky_jitter(1e-5):
            # --- NLPD TRAIN and TEST ---

            pred_y_test_rfm = likelihood_rfm(gp_rfm(test_x))  # MultivariateNormal 
            nlpd_test_rfm = gpytorch.metrics.negative_log_predictive_density(pred_y_test_rfm, test_y).item()
            pred_y_train_rfm = likelihood_rfm(gp_rfm(train_x))  # MultivariateNormal 
            nlpd_train_rfm = gpytorch.metrics.negative_log_predictive_density(pred_y_train_rfm, train_y).item()

            pred_y_test_rfm_ARD = likelihood_rfm_ARD(gp_rfm_ARD(test_x))  # MultivariateNormal 
            nlpd_test_rfm_ARD = gpytorch.metrics.negative_log_predictive_density(pred_y_test_rfm_ARD, test_y).item()
            pred_y_train_rfm_ARD = likelihood_rfm_ARD(gp_rfm_ARD(train_x))  # MultivariateNormal 
            nlpd_train_rfm_ARD = gpytorch.metrics.negative_log_predictive_density(pred_y_train_rfm_ARD, train_y).item()

            pred_y_test_rfm_ARD_each_iter = likelihood_rfm_ARD_each_iter(gp_rfm_ARD_each_iter(test_x))  # MultivariateNormal 
            nlpd_test_rfm_ARD_each_iter = gpytorch.metrics.negative_log_predictive_density(pred_y_test_rfm_ARD_each_iter, test_y).item()
            pred_y_train_rfm_ARD_each_iter = likelihood_rfm_ARD_each_iter(gp_rfm_ARD_each_iter(train_x))  # MultivariateNormal 
            nlpd_train_rfm_ARD_each_iter = gpytorch.metrics.negative_log_predictive_density(pred_y_train_rfm_ARD_each_iter, train_y).item()

            list_nlpd_train_rfm.append(nlpd_train_rfm); list_nlpd_train_rfm_ARD.append(nlpd_train_rfm_ARD); list_nlpd_train_rfm_ARD_each_iter.append(nlpd_train_rfm_ARD_each_iter)
            list_nlpd_rfm.append(nlpd_test_rfm); list_nlpd_rfm_ARD.append(nlpd_test_rfm_ARD); list_nlpd_rfm_ARD_each_iter.append(nlpd_test_rfm_ARD_each_iter)
            
            # --- NMLL TRAIN, TEST ---
            pred_rfm_train_std = pred_y_train_rfm.stddev
            cov_mat_rfm_train = torch.diag_embed(pred_rfm_train_std ** 2)   
            mvn_rfm_train = torch.distributions.MultivariateNormal(pred_y_train_rfm.mean, cov_mat_rfm_train)
            nll_rfm_train = -mvn_rfm_train.log_prob(train_y) / train_y.shape[0]
            pred_rfm_test_std = pred_y_test_rfm.stddev
            cov_mat_rfm_test = torch.diag_embed(pred_rfm_test_std ** 2)
            mvn_rfm_test = torch.distributions.MultivariateNormal(pred_y_test_rfm.mean, cov_mat_rfm_test)
            nll_rfm_test = -mvn_rfm_test.log_prob(test_y) / test_y.shape[0]

            pred_rfm_ARD_train_std = pred_y_train_rfm_ARD.stddev
            cov_mat_rfm_ARD_train = torch.diag_embed(pred_rfm_ARD_train_std ** 2)
            mvn_rfm_ARD_train = torch.distributions.MultivariateNormal(pred_y_train_rfm_ARD.mean, cov_mat_rfm_ARD_train)
            nll_rfm_ARD_train = -mvn_rfm_ARD_train.log_prob(train_y) / train_y.shape[0]
            pred_rfm_ARD_test_std = pred_y_test_rfm_ARD.stddev
            cov_mat_rfm_ARD_test = torch.diag_embed(pred_rfm_ARD_test_std ** 2)
            mvn_rfm_ARD_test = torch.distributions.MultivariateNormal(pred_y_test_rfm_ARD.mean, cov_mat_rfm_ARD_test)
            nll_rfm_ARD_test = -mvn_rfm_ARD_test.log_prob(test_y) / test_y.shape[0]

            pred_rfm_ARD_each_iter_train_std = pred_y_train_rfm_ARD_each_iter.stddev
            cov_mat_rfm_ARD_each_iter_train = torch.diag_embed(pred_rfm_ARD_each_iter_train_std ** 2)
            mvn_rfm_ARD_each_iter_train = torch.distributions.MultivariateNormal(pred_y_train_rfm_ARD_each_iter.mean, cov_mat_rfm_ARD_each_iter_train)
            nll_rfm_ARD_each_iter_train = -mvn_rfm_ARD_each_iter_train.log_prob(train_y) / train_y.shape[0]
            pred_rfm_ARD_each_iter_test_std = pred_y_test_rfm_ARD_each_iter.stddev
            cov_mat_rfm_ARD_each_iter_test = torch.diag_embed(pred_rfm_ARD_each_iter_test_std ** 2)
            mvn_rfm_ARD_each_iter_test = torch.distributions.MultivariateNormal(pred_y_test_rfm_ARD_each_iter.mean, cov_mat_rfm_ARD_each_iter_test)
            nll_rfm_ARD_each_iter_test = -mvn_rfm_ARD_each_iter_test.log_prob(test_y) / test_y.shape[0]

            list_nll_train_rfm.append(nll_rfm_train.item()); list_nll_train_rfm_ARD.append(nll_rfm_ARD_train.item()); list_nll_train_rfm_ARD_each_iter.append(nll_rfm_ARD_each_iter_train.item())
            list_nll_rfm.append(nll_rfm_test.item()); list_nll_rfm_ARD.append(nll_rfm_ARD_test.item()); list_nll_rfm_ARD_each_iter.append(nll_rfm_ARD_each_iter_test.item())

            quantile = 95
            qce_rfm = gpytorch.metrics.quantile_coverage_error(pred_y_test_rfm, test_y, quantile=quantile)
            qce_rfm_ARD = gpytorch.metrics.quantile_coverage_error(pred_y_test_rfm_ARD, test_y, quantile=quantile)
            qce_rfm_ARD_each_iter = gpytorch.metrics.quantile_coverage_error(pred_y_test_rfm_ARD_each_iter, test_y, quantile=quantile)

            list_coverage_rfm.append(float(qce_rfm.detach().cpu())); list_coverage_rfm_ARD.append(float(qce_rfm_ARD.detach().cpu())); list_coverage_rfm_ARD_each_iter.append(float(qce_rfm_ARD_each_iter.detach().cpu()))

nll_rfm_np = np.array(list_nll_rfm).reshape(len(list_seed), len(list_dim)); nll_rfm_ARD_np = np.array(list_nll_rfm_ARD).reshape(len(list_seed), len(list_dim)); nll_rfm_ARD_each_iter_np = np.array(list_nll_rfm_ARD_each_iter).reshape(len(list_seed), len(list_dim))
nll_rfm_mean = nll_rfm_np.mean(axis=0); nll_rfm_ARD_mean = nll_rfm_ARD_np.mean(axis=0); nll_rfm_ARD_each_iter_mean = nll_rfm_ARD_each_iter_np.mean(axis=0)
nll_rfm_std = nll_rfm_np.std(axis=0); nll_rfm_ARD_std = nll_rfm_ARD_np.std(axis=0); nll_rfm_ARD_each_iter_std = nll_rfm_ARD_each_iter_np.std(axis=0)

nll_train_rfm_np = np.array(list_nll_train_rfm).reshape(len(list_seed), len(list_dim)); nll_train_rfm_ARD_np = np.array(list_nll_train_rfm_ARD).reshape(len(list_seed), len(list_dim)); nll_train_rfm_ARD_each_iter_np = np.array(list_nll_train_rfm_ARD_each_iter).reshape(len(list_seed), len(list_dim))
nll_train_rfm_mean = nll_train_rfm_np.mean(axis=0); nll_train_rfm_ARD_mean = nll_train_rfm_ARD_np.mean(axis=0); nll_train_rfm_ARD_each_iter_mean = nll_train_rfm_ARD_each_iter_np.mean(axis=0)
nll_train_rfm_std = nll_train_rfm_np.std(axis=0); nll_train_rfm_ARD_std = nll_train_rfm_ARD_np.std(axis=0); nll_train_rfm_ARD_each_iter_std = nll_train_rfm_ARD_each_iter_np.std(axis=0)

nlpd_rfm_np = np.array(list_nlpd_rfm).reshape(len(list_seed), len(list_dim)); nlpd_rfm_ARD_np = np.array(list_nlpd_rfm_ARD).reshape(len(list_seed), len(list_dim)); nlpd_rfm_ARD_each_iter_np = np.array(list_nlpd_rfm_ARD_each_iter).reshape(len(list_seed), len(list_dim))
nlpd_rfm_mean = nlpd_rfm_np.mean(axis=0); nlpd_rfm_ARD_mean = nlpd_rfm_ARD_np.mean(axis=0); nlpd_rfm_ARD_each_iter_mean = nlpd_rfm_ARD_each_iter_np.mean(axis=0)
nlpd_rfm_std = nlpd_rfm_np.std(axis=0); nlpd_rfm_ARD_std = nlpd_rfm_ARD_np.std(axis=0); nlpd_rfm_ARD_each_iter_std = nlpd_rfm_ARD_each_iter_np.std(axis=0)

nlpd_train_rfm_np = np.array(list_nlpd_train_rfm).reshape(len(list_seed), len(list_dim)); nlpd_train_rfm_ARD_np = np.array(list_nlpd_train_rfm_ARD).reshape(len(list_seed), len(list_dim)); nlpd_train_rfm_ARD_each_iter_np = np.array(list_nlpd_train_rfm_ARD_each_iter).reshape(len(list_seed), len(list_dim))
nlpd_train_rfm_mean = nlpd_train_rfm_np.mean(axis=0); nlpd_train_rfm_ARD_mean = nlpd_train_rfm_ARD_np.mean(axis=0); nlpd_train_rfm_ARD_each_iter_mean = nlpd_train_rfm_ARD_each_iter_np.mean(axis=0)
nlpd_train_rfm_std = nlpd_train_rfm_np.std(axis=0); nlpd_train_rfm_ARD_std = nlpd_train_rfm_ARD_np.std(axis=0); nlpd_train_rfm_ARD_each_iter_std = nlpd_train_rfm_ARD_each_iter_np.std(axis=0)

coverage_rfm_np = np.array(list_coverage_rfm).reshape(len(list_seed), len(list_dim)); coverage_rfm_ARD_np = np.array(list_coverage_rfm_ARD).reshape(len(list_seed), len(list_dim)); coverage_rfm_ARD_each_iter_np = np.array(list_coverage_rfm_ARD_each_iter).reshape(len(list_seed), len(list_dim))
coverage_rfm_mean = coverage_rfm_np.mean(axis=0); coverage_rfm_ARD_mean = coverage_rfm_ARD_np.mean(axis=0); coverage_rfm_ARD_each_iter_mean = coverage_rfm_ARD_each_iter_np.mean(axis=0)
coverage_rfm_std = coverage_rfm_np.std(axis=0); coverage_rfm_ARD_std = coverage_rfm_ARD_np.std(axis=0); coverage_rfm_ARD_each_iter_std = coverage_rfm_ARD_each_iter_np.std(axis=0)

rmse_test_rfm_np = np.array(list_rmse_test_rfm).reshape(len(list_seed), len(list_dim)); rmse_test_rfm_ARD_np = np.array(list_rmse_test_rfm_ARD).reshape(len(list_seed), len(list_dim)); rmse_test_rfm_ARD_each_iter_np = np.array(list_rmse_test_rfm_ARD_each_iter).reshape(len(list_seed), len(list_dim))
rmse_test_rfm_mean = rmse_test_rfm_np.mean(axis=0); rmse_test_rfm_ARD_mean = rmse_test_rfm_ARD_np.mean(axis=0); rmse_test_rfm_ARD_each_iter_mean = rmse_test_rfm_ARD_each_iter_np.mean(axis=0)
rmse_test_rfm_std = rmse_test_rfm_np.std(axis=0); rmse_test_rfm_ARD_std = rmse_test_rfm_ARD_np.std(axis=0); rmse_test_rfm_ARD_each_iter_std = rmse_test_rfm_ARD_each_iter_np.std(axis=0)

rmse_test_realK_allseeds_np = np.array(rmse_test_realK_allseeds).reshape(len(list_seed), len(list_dim))
rmse_test_realK_mean = rmse_test_realK_allseeds_np.mean(axis=0)
rmse_test_realK_std = rmse_test_realK_allseeds_np.std(axis=0)


np.savez(fr'src\RFM_behaviour\Data\{folder_save}\NLL_data_over_dim.npz',
            dims=list_dim,
            nll_rfm_ARD_each_iter_np = np.array(list_nll_rfm_ARD_each_iter).reshape(len(list_seed), len(list_dim)),
            nll_rfm_ARD_np = np.array(list_nll_rfm_ARD).reshape(len(list_seed), len(list_dim)),
            nll_rfm_np = np.array(list_nll_rfm).reshape(len(list_seed), len(list_dim)),
            nll_train_rfm_ARD_each_iter_np = np.array(list_nll_train_rfm_ARD_each_iter).reshape(len(list_seed), len(list_dim)),
            nll_train_rfm_ARD_np = np.array(list_nll_train_rfm_ARD).reshape(len(list_seed), len(list_dim)),
            nll_train_rfm_np = np.array(list_nll_train_rfm).reshape(len(list_seed), len(list_dim)),
            nlpd_rfm_ARD_each_iter_np = np.array(list_nlpd_rfm_ARD_each_iter).reshape(len(list_seed), len(list_dim)),
            nlpd_rfm_ARD_np = np.array(list_nlpd_rfm_ARD).reshape(len(list_seed), len(list_dim)),
            nlpd_rfm_np = np.array(list_nlpd_rfm).reshape(len(list_seed), len(list_dim)),
            nlpd_train_rfm_ARD_each_iter_np = np.array(list_nlpd_train_rfm_ARD_each_iter).reshape(len(list_seed), len(list_dim)),
            nlpd_train_rfm_ARD_np = np.array(list_nlpd_train_rfm_ARD).reshape(len(list_seed), len(list_dim)),
            nlpd_train_rfm_np = np.array(list_nlpd_train_rfm).reshape(len(list_seed), len(list_dim)),
            coverage_rfm_ARD_each_iter_np = np.array(list_coverage_rfm_ARD_each_iter).reshape(len(list_seed), len(list_dim)),
            coverage_rfm_ARD_np = np.array(list_coverage_rfm_ARD).reshape(len(list_seed), len(list_dim)),
            coverage_rfm_np = np.array(list_coverage_rfm).reshape(len(list_seed), len(list_dim)),
            rmse_test_rfm_ARD_each_iter_np = np.array(list_rmse_test_rfm_ARD_each_iter).reshape(len(list_seed), len(list_dim)),
            rmse_test_rfm_ARD_np = np.array(list_rmse_test_rfm_ARD).reshape(len(list_seed), len(list_dim)),
            rmse_test_rfm_np = np.array(list_rmse_test_rfm).reshape(len(list_seed), len(list_dim)),
            rmse_test_realK_allseeds = np.array(rmse_test_realK_allseeds)
            )
    

plt.figure(figsize=(12, 8))
plt.errorbar(list_dim, rmse_test_rfm_ARD_mean, yerr=rmse_test_rfm_ARD_std, label='RFM ARD end', ls="--", markersize=10, markeredgewidth=1.5, marker='o', linewidth=2, color='green', alpha=0.7, capsize=5)
plt.errorbar(list_dim, rmse_test_rfm_mean, yerr=rmse_test_rfm_std, label='RFM no ARD', ls="--", markersize=10, markeredgewidth=1.5, marker='o', linewidth=2, color='red', alpha=0.7, capsize=5)
plt.errorbar(list_dim, rmse_test_rfm_ARD_each_iter_mean, yerr=rmse_test_rfm_ARD_each_iter_std, label='RFM ARD each it', ls="--", markersize=10, markeredgewidth=1.5, marker='o', linewidth=2, color='peru', alpha=0.7, capsize=5)
plt.errorbar(list_dim, rmse_test_realK_mean, yerr=rmse_test_realK_std, label='Real K', marker='o', linestyle='--', linewidth=2, color='black', alpha=0.7, capsize=5)
plt.xlabel('Dimension (d)', fontsize=14, fontweight='bold')
plt.ylabel('RMSE', fontsize=14, fontweight='bold')
plt.title(f'RMSE vs Dimension (d)', fontsize=16, fontweight='bold')
plt.xticks(fontsize=12)
plt.yticks(fontsize=12)
plt.yscale('log')
plt.legend(markerscale=0.6)
plt.grid(True, which="both", ls="--", linewidth=0.5)
plt.savefig(fr'src\Fig\behave_over_iteration\{folder_save}\rmse_over_d.png')
plt.close()

plt.figure(figsize=(12, 8))
plt.errorbar(list_dim, nll_train_rfm_ARD_mean, yerr=nll_train_rfm_ARD_std, label='RFM ARD end', ls="--", markersize=10, markeredgewidth=1.5, marker='o', linewidth=2, color='green', alpha=0.7, capsize=5)
plt.errorbar(list_dim, nll_train_rfm_mean, yerr=nll_train_rfm_std, label='RFM no ARD', ls="--", markersize=10, markeredgewidth=1.5, marker='o', linewidth=2, color='red', alpha=0.7, capsize=5)
plt.errorbar(list_dim, nll_train_rfm_ARD_each_iter_mean, yerr=nll_train_rfm_ARD_each_iter_std, label='RFM ARD each it', ls="--", markersize=10, markeredgewidth=1.5, marker='o', linewidth=2, color='peru', alpha=0.7, capsize=5)
plt.xlabel('Dimension (d)', fontsize=14, fontweight='bold')
plt.ylabel('Train NLL', fontsize=14, fontweight='bold')
plt.title(f'Train Negative Log-Likelihood vs Dimension (d)', fontsize=16, fontweight='bold')
plt.xticks(fontsize=12)
plt.yticks(fontsize=12)
plt.legend(markerscale=0.6)
plt.grid(True, which="both", ls="--", linewidth=0.5)
plt.savefig(fr'src\Fig\behave_over_iteration\{folder_save}\nll_train_over_d.png')
plt.close()

plt.figure(figsize=(12, 8))
plt.errorbar(list_dim, nll_rfm_ARD_mean, yerr=nll_rfm_ARD_std, label='RFM ARD end', ls="--", markersize=10, markeredgewidth=1.5, marker='o', linewidth=2, color='green', alpha=0.7, capsize=5)
plt.errorbar(list_dim, nll_rfm_mean, yerr=nll_rfm_std, label='RFM no ARD', ls="--", markersize=10, markeredgewidth=1.5, marker='o', linewidth=2, color='red', alpha=0.7, capsize=5)
plt.errorbar(list_dim, nll_rfm_ARD_each_iter_mean, yerr=nll_rfm_ARD_each_iter_std, label='RFM ARD each it', ls="--", markersize=10, markeredgewidth=1.5, marker='o', linewidth=2, color='peru', alpha=0.7, capsize=5)
plt.xlabel('Dimension (d)', fontsize=14, fontweight='bold')
plt.ylabel('Test NLL', fontsize=14, fontweight='bold')
plt.title(f'Test Negative Log-Likelihood vs Dimension (d)', fontsize=16, fontweight='bold')
plt.xticks(fontsize=12)
plt.yticks(fontsize=12)
plt.legend(markerscale=0.6)
plt.grid(True, which="both", ls="--", linewidth=0.5)
plt.savefig(fr'src\Fig\behave_over_iteration\{folder_save}\nll_test_over_d.png')
plt.close()

plt.figure(figsize=(12, 8))
plt.errorbar(list_dim, nlpd_train_rfm_ARD_mean, yerr=nlpd_train_rfm_ARD_std, label='RFM ARD end', ls="--", markersize=10, markeredgewidth=1.5, marker='o', linewidth=2, color='green', alpha=0.7, capsize=5)
plt.errorbar(list_dim, nlpd_train_rfm_mean, yerr=nlpd_train_rfm_std, label='RFM no ARD', ls="--", markersize=10, markeredgewidth=1.5, marker='o', linewidth=2, color='red', alpha=0.7, capsize=5)
plt.errorbar(list_dim, nlpd_train_rfm_ARD_each_iter_mean, yerr=nlpd_train_rfm_ARD_each_iter_std, label='RFM ARD each it', ls="--", markersize=10, markeredgewidth=1.5, marker='o', linewidth=2, color='peru', alpha=0.7, capsize=5)  
plt.xlabel('Dimension (d)', fontsize=14, fontweight='bold')
plt.ylabel('Train NLPD', fontsize=14, fontweight='bold')
plt.title(f'Train Negative Log Predictive Density vs Dimension (d)', fontsize=16, fontweight='bold')
plt.xticks(fontsize=12)
plt.yticks(fontsize=12)
plt.legend(markerscale=0.6)
plt.grid(True, which="both", ls="--", linewidth=0.5)
plt.savefig(fr'src\Fig\behave_over_iteration\{folder_save}\nlpd_train_over_d.png')
plt.close()

plt.figure(figsize=(12, 8))
plt.errorbar(list_dim, nlpd_rfm_ARD_mean, yerr=nlpd_rfm_ARD_std, label='RFM ARD end', ls="--",markersize=10, markeredgewidth=1.5, marker='o', linewidth=2, color='green', alpha=0.7, capsize=5)
plt.errorbar(list_dim, nlpd_rfm_mean, yerr=nlpd_rfm_std, label='RFM no ARD', ls="--", markersize=10, markeredgewidth=1.5, marker='o', linewidth=2, color='red', alpha=0.7, capsize=5)
plt.errorbar(list_dim, nlpd_rfm_ARD_each_iter_mean, yerr=nlpd_rfm_ARD_each_iter_std, label='RFM ARD each it', ls="--", markersize=10, markeredgewidth=1.5, marker='o', linewidth=2, color='peru', alpha=0.7, capsize=5)  
plt.xlabel('Dimension (d)', fontsize=14, fontweight='bold')
plt.ylabel('Test NLPD', fontsize=14, fontweight='bold')
plt.title(f'Test Negative Log Predictive Density vs Dimension (d)', fontsize=16, fontweight='bold')
plt.xticks(fontsize=12)
plt.yticks(fontsize=12)
plt.legend()
plt.grid(True, which="both", ls="--", linewidth=0.5)
plt.savefig(fr'src\Fig\behave_over_iteration\{folder_save}\nlpd_test_over_d.png')
plt.close()

plt.figure(figsize=(12, 8))
plt.errorbar(list_dim, coverage_rfm_ARD_mean, yerr=coverage_rfm_ARD_std, label='RFM ARD end', ls="--", markersize=10, markeredgewidth=1.5, marker='o', linewidth=2, color='green', alpha=0.7, capsize=5)
plt.errorbar(list_dim, coverage_rfm_mean, yerr=coverage_rfm_std, label='RFM no ARD', ls="--", markersize=10, markeredgewidth=1.5,marker='o', linewidth=2, color='red', alpha=0.7, capsize=5)
plt.errorbar(list_dim, coverage_rfm_ARD_each_iter_mean, yerr=coverage_rfm_ARD_each_iter_std, label='RFM ARD each it',ls="--", markersize=10, markeredgewidth=1.5, marker='o', linewidth=2, color='peru', alpha=0.7, capsize=5)  
plt.xlabel('Dimension (d)', fontsize=14, fontweight='bold')
plt.ylabel('Quantile Coverage Error (95%)', fontsize=14, fontweight='bold')
plt.title(f'Coverage (QCE 95%) vs Dimension (d)', fontsize=16, fontweight='bold')
plt.xticks(fontsize=12)
plt.yticks(fontsize=12)
plt.legend(markerscale=0.6)
plt.grid(True, which="both", ls="--", linewidth=0.5)
plt.savefig(fr'src\Fig\behave_over_iteration\{folder_save}\coverage_over_d.png')
plt.close()