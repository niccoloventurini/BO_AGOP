from utils import  create_synth_joint, K_mah, RFM, train_gp, get_gpy_model, toy_data
import numpy as np
import matplotlib.pyplot as plt
import torch
import os
import copy
import gpytorch

list_seed = [0, 1, 2, 3, 4]
T_gp = 250
# list_dim = [15]
# list_dim = [2,5,10,15]
list_dim = [10,15,30] # for toy data, since the function only depends on first 10 dimensions

# list_n = [10,20,30,40,50,75,100,125,150,200,250,300,500,700,900,1000]
list_n = [700,900,1000]

test_n = 500

# folder_save = f'NLL_M_sparse(d15_zeros_1_3_5_10)'
folder_save = f'NLL_toy_data'
dtype  = torch.float32

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

if not os.path.exists(fr'src\Fig\behave_over_iteration\\NLL_tr_norm_NO_preproc\{folder_save}'):
    os.makedirs(fr'src\Fig\behave_over_iteration\\NLL_tr_norm_NO_preproc\{folder_save}')
else:
    input(f"Folder src\Fig\\behave_over_iteration\\NLL_tr_norm_NO_preproc\{folder_save} already exists. Press Enter to continue and overwrite, or Ctrl+C to abort.")
if not os.path.exists(fr'src\RFM_behaviour\Data\\NLL_tr_norm_NO_preproc\{folder_save}'):
    os.makedirs(fr'src\RFM_behaviour\Data\\NLL_tr_norm_NO_preproc\{folder_save}')
else:
    input(f"Folder src\RFM_behaviour\Data\\NLL_tr_norm_NO_preproc\{folder_save} already exists. Press Enter to continue and overwrite, or Ctrl+C to abort.")

for dim in list_dim:
    list_rmse_test_gp_full = []; list_nlpd_gp_full = []; list_nlpd_train_gp_full = []; list_coverage_gp_full = []; list_nll_gp_full = []; list_nll_train_gp_full = []

    list_rmse_test_gp = []; list_nlpd_gp = []; list_nlpd_train_gp = []; list_coverage_gp = []; list_nll_gp = []; list_nll_train_gp = []

    list_rmse_test_rfm = []; list_nlpd_rfm = []; list_nlpd_train_rfm = []; list_coverage_rfm = []; list_nll_rfm = []; list_nll_train_rfm = []

    list_rmse_test_rfm_ARD = []; list_nlpd_rfm_ARD = []; list_nlpd_train_rfm_ARD = []; list_coverage_rfm_ARD = []; list_nll_rfm_ARD = []; list_nll_train_rfm_ARD = []

    list_rmse_test_rfm_ARD_each_iter = []; list_nlpd_rfm_ARD_each_iter = []; list_nlpd_train_rfm_ARD_each_iter = []; list_coverage_rfm_ARD_each_iter = []; list_nll_rfm_ARD_each_iter = []; list_nll_train_rfm_ARD_each_iter = []

    # rmse_test_realK_allseeds = []

    for seed in list_seed:
        torch.manual_seed(seed)
        np.random.seed(seed)
        
        for n in list_n:
            print(f"Seed {seed}, n={n}, dim={dim}")
            # create the train and test data outside the loop with the highest n, then just select the first n points for each n in list_n
            # X_train_rot_full, y_train_rot_full, X_test_rot, y_test_rot, M_true_rot, mu_te_rot, z_train_rot, z_test_rot = create_synth_joint(
            #     n=n, d=dim, m_test=test_n, gamma=1, var=1.0, rotate=True, seed=seed, force_zeros=None, kernel_type='Matern'
            # )

            X_train_rot_full, y_train_rot_full, X_test_rot, y_test_rot = toy_data(n=n, d=dim, n_test=test_n, seed=seed)

            # K_true_rot = K_mah(X1=X_train_rot_full, X2=X_train_rot_full, M=M_true_rot, gamma=1, var=1.0)  

            X_train = X_train_rot_full
            y_train = y_train_rot_full

            model_gp_full, likelihood_gp_full, K_gp_full, list_loss_gp_full, M_gp_full, gamma_gp_full, list_rmse_train_gp_full, _, _, _, _ = train_gp(
                    T=T_gp, X_train=torch.tensor(X_train, dtype=dtype), y_train=torch.tensor(y_train, dtype=dtype), X_test=None, y_test=None, full_metric=True,K_true=None, M_true=None
                )

            model_gp, likelihood_gp, K_gp, list_loss_gp, M_gp, gamma_gp, list_rmse_train_gp, _, _, _, _ = train_gp(
                    T=T_gp, X_train=torch.tensor(X_train, dtype=dtype), y_train=torch.tensor(y_train, dtype=dtype), X_test=None, y_test=None, full_metric=False,K_true=None, M_true=None
                )
            
            model_gp_full = model_gp_full.to(device); likelihood_gp_full = likelihood_gp_full.to(device)
            model_gp = model_gp.to(device); likelihood_gp = likelihood_gp.to(device)

            rfm_model = RFM(
                            X_train=X_train, y_train=y_train.flatten(), T=3, norm_control=False, gamma=1.0, eps=1e-3, lam=1e-3, K_true=None, baseline=False, ARD=False, alignf=False, y_train_full=None, each_iter=False, M_true=None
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

            model_gp.eval(); likelihood_gp.eval(); model_gp_full.eval(); likelihood_gp_full.eval(); gp_rfm.eval(); likelihood_rfm.eval(); gp_rfm_ARD.eval(); likelihood_rfm_ARD.eval(); gp_rfm_ARD_each_iter.eval(); likelihood_rfm_ARD_each_iter.eval()

            with torch.no_grad(), gpytorch.settings.fast_pred_var():
                pred_gp_full = likelihood_gp_full(model_gp_full(test_x))
                pred_gp = likelihood_gp(model_gp(test_x))
                pred_rfm = likelihood_rfm(gp_rfm(test_x))
                pred_rfm_ARD = likelihood_rfm_ARD(gp_rfm_ARD(test_x))
                pred_rfm_ARD_each_iter = likelihood_rfm_ARD_each_iter(gp_rfm_ARD_each_iter(test_x))
            list_rmse_test_gp_full.append(torch.sqrt(torch.mean((pred_gp_full.mean - test_y)**2)).item())
            list_rmse_test_gp.append(torch.sqrt(torch.mean((pred_gp.mean - test_y)**2)).item())
            list_rmse_test_rfm_ARD_each_iter.append(torch.sqrt(torch.mean((pred_rfm_ARD_each_iter.mean - test_y)**2)).item())
            list_rmse_test_rfm_ARD.append(torch.sqrt(torch.mean((pred_rfm_ARD.mean - test_y)**2)).item())
            list_rmse_test_rfm.append(torch.sqrt(torch.mean((pred_rfm.mean - test_y)**2)).item())
            # add the rmse of the real gp model on test data
            # y_true_pred = torch.tensor(mu_te_rot, dtype=torch.float64)
            # y_true_test = torch.tensor(y_test_rot, dtype=torch.float64)

            # rmse_true = torch.sqrt(torch.mean((y_true_pred - y_true_test)**2)).item()
            # rmse_test_realK_allseeds.append(rmse_true)
            
            with torch.no_grad(), gpytorch.settings.fast_pred_var(),  gpytorch.settings.cholesky_jitter(1e-3):
                # --- NLPD TRAIN and TEST ---
                pred_y_test_gp = likelihood_gp(model_gp(test_x))  # MultivariateNormal 
                nlpd_test_gp = gpytorch.metrics.negative_log_predictive_density(pred_y_test_gp, test_y).item()
                pred_y_train_gp = likelihood_gp(model_gp(train_x))  # MultivariateNormal 
                nlpd_train_gp = gpytorch.metrics.negative_log_predictive_density(pred_y_train_gp, train_y).item()

                pred_y_test_gp_full = likelihood_gp_full(model_gp_full(test_x))  # MultivariateNormal 
                nlpd_test_gp_full = gpytorch.metrics.negative_log_predictive_density(pred_y_test_gp_full, test_y).item()
                pred_y_train_gp_full = likelihood_gp_full(model_gp_full(train_x))  # MultivariateNormal 
                nlpd_train_gp_full = gpytorch.metrics.negative_log_predictive_density(pred_y_train_gp_full, train_y).item()

                pred_y_test_rfm = likelihood_rfm(gp_rfm(test_x))  # MultivariateNormal 
                nlpd_test_rfm = gpytorch.metrics.negative_log_predictive_density(pred_y_test_rfm, test_y).item()
                pred_y_train_rfm = likelihood_rfm(gp_rfm(train_x))  # MultivariateNormal 
                nlpd_train_rfm = gpytorch.metrics.negative_log_predictive_density(pred_y_train_rfm, train_y).item()

                pred_y_test_rfm_ARD = likelihood_rfm_ARD(gp_rfm_ARD(test_x))  # MultivariateNormal 
                nlpd_test_rfm_ARD = gpytorch.metrics.negative_log_predictive_density(pred_y_test_rfm_ARD, test_y).item()
                pred_y_train_rfm_ARD = likelihood_rfm_ARD(gp_rfm_ARD(train_x))  # MultivariateNormal 
                nlpd_train_rfm_ARD = gpytorch.metrics.negative_log_predictive_density(pred_y_train_rfm_ARD, train_y).item()

                try:
                    pred_y_test_rfm_ARD_each_iter = likelihood_rfm_ARD_each_iter(gp_rfm_ARD_each_iter(test_x))  # MultivariateNormal 
                    nlpd_test_rfm_ARD_each_iter = gpytorch.metrics.negative_log_predictive_density(pred_y_test_rfm_ARD_each_iter, test_y).item()
                except:
                    # the problem could be due to float32 implementation of torch.linalg.eigvalsh which is used in gpytorch to check positive definiteness of covariance matrix
                    test_x_double = test_x.detach().to(dtype=torch.float64); test_y_double = test_y.detach().to(dtype=torch.float64) # convert to double precision
                    gp_rfm_ARD_each_iter_64 = copy.deepcopy(gp_rfm_ARD_each_iter).to(dtype=torch.float64); likelihood_rfm_ARD_each_iter_64 = copy.deepcopy(likelihood_rfm_ARD_each_iter).to(dtype=torch.float64)
                    gp_rfm_ARD_each_iter_64.eval(); likelihood_rfm_ARD_each_iter_64.eval()
                    with torch.no_grad(), gpytorch.settings.fast_pred_var(False), gpytorch.settings.cholesky_jitter(1e-3):
                        pred_y_test_rfm_ARD_each_iter_64 = likelihood_rfm_ARD_each_iter_64(gp_rfm_ARD_each_iter_64(test_x_double))
                        nlpd_test_rfm_ARD_each_iter = gpytorch.metrics.negative_log_predictive_density(pred_y_test_rfm_ARD_each_iter_64, test_y_double).item()

                pred_y_train_rfm_ARD_each_iter = likelihood_rfm_ARD_each_iter(gp_rfm_ARD_each_iter(train_x))  # MultivariateNormal 
                nlpd_train_rfm_ARD_each_iter = gpytorch.metrics.negative_log_predictive_density(pred_y_train_rfm_ARD_each_iter, train_y).item()

                list_nlpd_train_gp.append(nlpd_train_gp); list_nlpd_train_gp_full.append(nlpd_train_gp_full); list_nlpd_train_rfm.append(nlpd_train_rfm); list_nlpd_train_rfm_ARD.append(nlpd_train_rfm_ARD); list_nlpd_train_rfm_ARD_each_iter.append(nlpd_train_rfm_ARD_each_iter)
                list_nlpd_gp.append(nlpd_test_gp); list_nlpd_gp_full.append(nlpd_test_gp_full); list_nlpd_rfm.append(nlpd_test_rfm); list_nlpd_rfm_ARD.append(nlpd_test_rfm_ARD); list_nlpd_rfm_ARD_each_iter.append(nlpd_test_rfm_ARD_each_iter)
                
                # --- NMLL TRAIN, TEST ---
                pred_gp_train_std = pred_y_train_gp.stddev
                cov_mat_gp_train = torch.diag_embed(pred_gp_train_std ** 2)
                mvn_gp_train = torch.distributions.MultivariateNormal(pred_y_train_gp.mean, cov_mat_gp_train)
                nll_gp_train = -mvn_gp_train.log_prob(train_y) / train_y.shape[0]
                pred_gp_test_std = pred_y_test_gp.stddev
                cov_mat_gp_test = torch.diag_embed(pred_gp_test_std ** 2)
                mvn_gp_test = torch.distributions.MultivariateNormal(pred_y_test_gp.mean, cov_mat_gp_test)
                nll_gp_test = -mvn_gp_test.log_prob(test_y) / test_y.shape[0]

                pred_gp_full_train_std = pred_y_train_gp_full.stddev
                cov_mat_gp_full_train = torch.diag_embed(pred_gp_full_train_std ** 2)
                mvn_gp_full_train = torch.distributions.MultivariateNormal(pred_y_train_gp_full.mean, cov_mat_gp_full_train)
                nll_gp_full_train = -mvn_gp_full_train.log_prob(train_y) / train_y.shape[0]
                pred_gp_full_test_std = pred_y_test_gp_full.stddev
                cov_mat_gp_full_test = torch.diag_embed(pred_gp_full_test_std ** 2)
                mvn_gp_full_test = torch.distributions.MultivariateNormal(pred_y_test_gp_full.mean, cov_mat_gp_full_test)
                nll_gp_full_test = -mvn_gp_full_test.log_prob(test_y) / test_y.shape[0]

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

                list_nll_train_gp.append(nll_gp_train.item()); list_nll_train_gp_full.append(nll_gp_full_train.item()); list_nll_train_rfm.append(nll_rfm_train.item()); list_nll_train_rfm_ARD.append(nll_rfm_ARD_train.item()); list_nll_train_rfm_ARD_each_iter.append(nll_rfm_ARD_each_iter_train.item())
                list_nll_gp.append(nll_gp_test.item()); list_nll_gp_full.append(nll_gp_full_test.item()); list_nll_rfm.append(nll_rfm_test.item()); list_nll_rfm_ARD.append(nll_rfm_ARD_test.item()); list_nll_rfm_ARD_each_iter.append(nll_rfm_ARD_each_iter_test.item())

                quantile = 95
                qce_gp = gpytorch.metrics.quantile_coverage_error(pred_y_test_gp, test_y, quantile=quantile)
                qce_gp_full = gpytorch.metrics.quantile_coverage_error(pred_y_test_gp_full, test_y, quantile=quantile)
                qce_rfm = gpytorch.metrics.quantile_coverage_error(pred_y_test_rfm, test_y, quantile=quantile)
                qce_rfm_ARD = gpytorch.metrics.quantile_coverage_error(pred_y_test_rfm_ARD, test_y, quantile=quantile)
                qce_rfm_ARD_each_iter = gpytorch.metrics.quantile_coverage_error(pred_y_test_rfm_ARD_each_iter, test_y, quantile=quantile)

                list_coverage_gp.append(float(qce_gp.detach().cpu())); list_coverage_gp_full.append(float(qce_gp_full.detach().cpu())); list_coverage_rfm.append(float(qce_rfm.detach().cpu())); list_coverage_rfm_ARD.append(float(qce_rfm_ARD.detach().cpu())); list_coverage_rfm_ARD_each_iter.append(float(qce_rfm_ARD_each_iter.detach().cpu()))

    nll_gp_np = np.array(list_nll_gp).reshape(len(list_seed), len(list_n)); nll_gp_full_np = np.array(list_nll_gp_full).reshape(len(list_seed), len(list_n)); nll_rfm_np = np.array(list_nll_rfm).reshape(len(list_seed), len(list_n)); nll_rfm_ARD_np = np.array(list_nll_rfm_ARD).reshape(len(list_seed), len(list_n)); nll_rfm_ARD_each_iter_np = np.array(list_nll_rfm_ARD_each_iter).reshape(len(list_seed), len(list_n))
    nll_gp_mean = nll_gp_np.mean(axis=0); nll_gp_full_mean = nll_gp_full_np.mean(axis=0); nll_rfm_mean = nll_rfm_np.mean(axis=0); nll_rfm_ARD_mean = nll_rfm_ARD_np.mean(axis=0); nll_rfm_ARD_each_iter_mean = nll_rfm_ARD_each_iter_np.mean(axis=0)
    nll_gp_std = nll_gp_np.std(axis=0); nll_gp_full_std = nll_gp_full_np.std(axis=0); nll_rfm_std = nll_rfm_np.std(axis=0); nll_rfm_ARD_std = nll_rfm_ARD_np.std(axis=0); nll_rfm_ARD_each_iter_std = nll_rfm_ARD_each_iter_np.std(axis=0)

    nll_train_gp_np = np.array(list_nll_train_gp).reshape(len(list_seed), len(list_n)); nll_train_gp_full_np = np.array(list_nll_train_gp_full).reshape(len(list_seed), len(list_n)); nll_train_rfm_np = np.array(list_nll_train_rfm).reshape(len(list_seed), len(list_n)); nll_train_rfm_ARD_np = np.array(list_nll_train_rfm_ARD).reshape(len(list_seed), len(list_n)); nll_train_rfm_ARD_each_iter_np = np.array(list_nll_train_rfm_ARD_each_iter).reshape(len(list_seed), len(list_n))
    nll_train_gp_mean = nll_train_gp_np.mean(axis=0); nll_train_gp_full_mean = nll_train_gp_full_np.mean(axis=0); nll_train_rfm_mean = nll_train_rfm_np.mean(axis=0); nll_train_rfm_ARD_mean = nll_train_rfm_ARD_np.mean(axis=0); nll_train_rfm_ARD_each_iter_mean = nll_train_rfm_ARD_each_iter_np.mean(axis=0)
    nll_train_gp_std = nll_train_gp_np.std(axis=0); nll_train_gp_full_std = nll_train_gp_full_np.std(axis=0); nll_train_rfm_std = nll_train_rfm_np.std(axis=0); nll_train_rfm_ARD_std = nll_train_rfm_ARD_np.std(axis=0); nll_train_rfm_ARD_each_iter_std = nll_train_rfm_ARD_each_iter_np.std(axis=0)

    nlpd_gp_np = np.array(list_nlpd_gp).reshape(len(list_seed), len(list_n)); nlpd_gp_full_np = np.array(list_nlpd_gp_full).reshape(len(list_seed), len(list_n)); nlpd_rfm_np = np.array(list_nlpd_rfm).reshape(len(list_seed), len(list_n)); nlpd_rfm_ARD_np = np.array(list_nlpd_rfm_ARD).reshape(len(list_seed), len(list_n)); nlpd_rfm_ARD_each_iter_np = np.array(list_nlpd_rfm_ARD_each_iter).reshape(len(list_seed), len(list_n))
    nlpd_gp_mean = nlpd_gp_np.mean(axis=0); nlpd_gp_full_mean = nlpd_gp_full_np.mean(axis=0); nlpd_rfm_mean = nlpd_rfm_np.mean(axis=0); nlpd_rfm_ARD_mean = nlpd_rfm_ARD_np.mean(axis=0); nlpd_rfm_ARD_each_iter_mean = nlpd_rfm_ARD_each_iter_np.mean(axis=0)
    nlpd_gp_std = nlpd_gp_np.std(axis=0); nlpd_gp_full_std = nlpd_gp_full_np.std(axis=0); nlpd_rfm_std = nlpd_rfm_np.std(axis=0); nlpd_rfm_ARD_std = nlpd_rfm_ARD_np.std(axis=0); nlpd_rfm_ARD_each_iter_std = nlpd_rfm_ARD_each_iter_np.std(axis=0)

    nlpd_train_gp_np = np.array(list_nlpd_train_gp).reshape(len(list_seed), len(list_n)); nlpd_train_gp_full_np = np.array(list_nlpd_train_gp_full).reshape(len(list_seed), len(list_n)); nlpd_train_rfm_np = np.array(list_nlpd_train_rfm).reshape(len(list_seed), len(list_n)); nlpd_train_rfm_ARD_np = np.array(list_nlpd_train_rfm_ARD).reshape(len(list_seed), len(list_n)); nlpd_train_rfm_ARD_each_iter_np = np.array(list_nlpd_train_rfm_ARD_each_iter).reshape(len(list_seed), len(list_n))
    nlpd_train_gp_mean = nlpd_train_gp_np.mean(axis=0); nlpd_train_gp_full_mean = nlpd_train_gp_full_np.mean(axis=0); nlpd_train_rfm_mean = nlpd_train_rfm_np.mean(axis=0); nlpd_train_rfm_ARD_mean = nlpd_train_rfm_ARD_np.mean(axis=0); nlpd_train_rfm_ARD_each_iter_mean = nlpd_train_rfm_ARD_each_iter_np.mean(axis=0)
    nlpd_train_gp_std = nlpd_train_gp_np.std(axis=0); nlpd_train_gp_full_std = nlpd_train_gp_full_np.std(axis=0); nlpd_train_rfm_std = nlpd_train_rfm_np.std(axis=0); nlpd_train_rfm_ARD_std = nlpd_train_rfm_ARD_np.std(axis=0); nlpd_train_rfm_ARD_each_iter_std = nlpd_train_rfm_ARD_each_iter_np.std(axis=0)

    coverage_gp_np = np.array(list_coverage_gp).reshape(len(list_seed), len(list_n)); coverage_gp_full_np = np.array(list_coverage_gp_full).reshape(len(list_seed), len(list_n)); coverage_rfm_np = np.array(list_coverage_rfm).reshape(len(list_seed), len(list_n)); coverage_rfm_ARD_np = np.array(list_coverage_rfm_ARD).reshape(len(list_seed), len(list_n)); coverage_rfm_ARD_each_iter_np = np.array(list_coverage_rfm_ARD_each_iter).reshape(len(list_seed), len(list_n))
    coverage_gp_mean = coverage_gp_np.mean(axis=0); coverage_gp_full_mean = coverage_gp_full_np.mean(axis=0); coverage_rfm_mean = coverage_rfm_np.mean(axis=0); coverage_rfm_ARD_mean = coverage_rfm_ARD_np.mean(axis=0); coverage_rfm_ARD_each_iter_mean = coverage_rfm_ARD_each_iter_np.mean(axis=0)
    coverage_gp_std = coverage_gp_np.std(axis=0); coverage_gp_full_std = coverage_gp_full_np.std(axis=0); coverage_rfm_std = coverage_rfm_np.std(axis=0); coverage_rfm_ARD_std = coverage_rfm_ARD_np.std(axis=0); coverage_rfm_ARD_each_iter_std = coverage_rfm_ARD_each_iter_np.std(axis=0)

    rmse_test_gp_np = np.array(list_rmse_test_gp).reshape(len(list_seed), len(list_n)); rmse_test_gp_full_np = np.array(list_rmse_test_gp_full).reshape(len(list_seed), len(list_n)); rmse_test_rfm_np = np.array(list_rmse_test_rfm).reshape(len(list_seed), len(list_n)); rmse_test_rfm_ARD_np = np.array(list_rmse_test_rfm_ARD).reshape(len(list_seed), len(list_n)); rmse_test_rfm_ARD_each_iter_np = np.array(list_rmse_test_rfm_ARD_each_iter).reshape(len(list_seed), len(list_n))
    rmse_test_gp_mean = rmse_test_gp_np.mean(axis=0); rmse_test_gp_full_mean = rmse_test_gp_full_np.mean(axis=0); rmse_test_rfm_mean = rmse_test_rfm_np.mean(axis=0); rmse_test_rfm_ARD_mean = rmse_test_rfm_ARD_np.mean(axis=0); rmse_test_rfm_ARD_each_iter_mean = rmse_test_rfm_ARD_each_iter_np.mean(axis=0)
    rmse_test_gp_std = rmse_test_gp_np.std(axis=0); rmse_test_gp_full_std = rmse_test_gp_full_np.std(axis=0); rmse_test_rfm_std = rmse_test_rfm_np.std(axis=0); rmse_test_rfm_ARD_std = rmse_test_rfm_ARD_np.std(axis=0); rmse_test_rfm_ARD_each_iter_std = rmse_test_rfm_ARD_each_iter_np.std(axis=0)

    # rmse_test_realK_allseeds_np = np.array(rmse_test_realK_allseeds).reshape(len(list_seed), len(list_n))
    # rmse_test_realK_mean = rmse_test_realK_allseeds_np.mean(axis=0)
    # rmse_test_realK_std = rmse_test_realK_allseeds_np.std(axis=0)

    
    np.savez(fr'src\RFM_behaviour\Data\{folder_save}\wasserstein_metric_data_d{dim}.npz',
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
                nlpd_gp_full_np = np.array(list_nlpd_gp_full).reshape(len(list_seed), len(list_n)),
                nlpd_gp_np = np.array(list_nlpd_gp).reshape(len(list_seed), len(list_n)),
                nlpd_rfm_ARD_each_iter_np = np.array(list_nlpd_rfm_ARD_each_iter).reshape(len(list_seed), len(list_n)),
                nlpd_rfm_ARD_np = np.array(list_nlpd_rfm_ARD).reshape(len(list_seed), len(list_n)),
                nlpd_rfm_np = np.array(list_nlpd_rfm).reshape(len(list_seed), len(list_n)),
                nlpd_train_gp_full_np = np.array(list_nlpd_train_gp_full).reshape(len(list_seed), len(list_n)),
                nlpd_train_gp_np = np.array(list_nlpd_train_gp).reshape(len(list_seed), len(list_n)),
                nlpd_train_rfm_ARD_each_iter_np = np.array(list_nlpd_train_rfm_ARD_each_iter).reshape(len(list_seed), len(list_n)),
                nlpd_train_rfm_ARD_np = np.array(list_nlpd_train_rfm_ARD).reshape(len(list_seed), len(list_n)),
                nlpd_train_rfm_np = np.array(list_nlpd_train_rfm).reshape(len(list_seed), len(list_n)),
                coverage_gp_full_np = np.array(list_coverage_gp_full).reshape(len(list_seed), len(list_n)),
                coverage_gp_np = np.array(list_coverage_gp).reshape(len(list_seed), len(list_n)),
                coverage_rfm_ARD_each_iter_np = np.array(list_coverage_rfm_ARD_each_iter).reshape(len(list_seed), len(list_n)),
                coverage_rfm_ARD_np = np.array(list_coverage_rfm_ARD).reshape(len(list_seed), len(list_n)),
                coverage_rfm_np = np.array(list_coverage_rfm).reshape(len(list_seed), len(list_n)),
                rmse_test_gp_full_np = np.array(list_rmse_test_gp_full).reshape(len(list_seed), len(list_n)),
                rmse_test_gp_np = np.array(list_rmse_test_gp).reshape(len(list_seed), len(list_n)),
                rmse_test_rfm_ARD_each_iter_np = np.array(list_rmse_test_rfm_ARD_each_iter).reshape(len(list_seed), len(list_n)),
                rmse_test_rfm_ARD_np = np.array(list_rmse_test_rfm_ARD).reshape(len(list_seed), len(list_n)),
                rmse_test_rfm_np = np.array(list_rmse_test_rfm).reshape(len(list_seed), len(list_n)),
                # rmse_test_realK_allseeds = np.array(rmse_test_realK_allseeds)
                )
    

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
    plt.xlabel('Number of training points n', fontsize=14, fontweight='bold')
    plt.ylabel('RMSE', fontsize=14, fontweight='bold')
    plt.title(f'RMSE vs Number of Training Points (d={dim})', fontsize=16, fontweight='bold')
    plt.xticks(fontsize=12)
    plt.yticks(fontsize=12)
    plt.yscale('log')
    plt.legend()
    plt.grid(True, which="both", ls="--", linewidth=0.5)
    plt.savefig(fr'src\Fig\behave_over_iteration\{folder_save}\rmse_d{dim}.png')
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
    plt.xlabel('Number of training points n', fontsize=14, fontweight='bold')
    plt.ylabel('Train NLL', fontsize=14, fontweight='bold')
    plt.title(f'Train Negative Log-Likelihood vs Number of Training Points (d={dim})', fontsize=16, fontweight='bold')
    plt.xticks(fontsize=12)
    plt.yticks(fontsize=12)
    plt.legend()
    plt.grid(True, which="both", ls="--", linewidth=0.5)
    plt.savefig(fr'src\Fig\behave_over_iteration\{folder_save}\nll_train_d{dim}.png')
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
    plt.xlabel('Number of training points n', fontsize=14, fontweight='bold')
    plt.ylabel('Test NLL', fontsize=14, fontweight='bold')
    plt.title(f'Test Negative Log-Likelihood vs Number of Training Points (d={dim})', fontsize=16, fontweight='bold')
    plt.xticks(fontsize=12)
    plt.yticks(fontsize=12)
    plt.legend()
    plt.grid(True, which="both", ls="--", linewidth=0.5)
    plt.savefig(fr'src\Fig\behave_over_iteration\{folder_save}\nll_test_d{dim}.png')
    plt.close()

    plt.figure(figsize=(12, 8))
    plt.plot(list_n, nlpd_train_gp_full_mean, label='GP Full', marker='o', linewidth=2, color='blue')
    plt.fill_between(list_n, nlpd_train_gp_full_mean - nlpd_train_gp_full_std, nlpd_train_gp_full_mean + nlpd_train_gp_full_std, alpha=0.2, color='blue')
    plt.plot(list_n, nlpd_train_gp_mean, label='GP', marker='o', linewidth=2, color='violet')
    plt.fill_between(list_n, nlpd_train_gp_mean - nlpd_train_gp_std, nlpd_train_gp_mean + nlpd_train_gp_std, alpha=0.2, color='violet')
    plt.plot(list_n, nlpd_train_rfm_ARD_mean, label='RFM ARD end', marker='o', linewidth=2, color='green')
    plt.fill_between(list_n, nlpd_train_rfm_ARD_mean - nlpd_train_rfm_ARD_std, nlpd_train_rfm_ARD_mean + nlpd_train_rfm_ARD_std, alpha=0.2, color='green')
    plt.plot(list_n, nlpd_train_rfm_mean, label='RFM no ARD', marker='o', linewidth=2, color='red')
    plt.fill_between(list_n, nlpd_train_rfm_mean - nlpd_train_rfm_std, nlpd_train_rfm_mean + nlpd_train_rfm_std, alpha=0.2, color='red')
    plt.plot(list_n, nlpd_train_rfm_ARD_each_iter_mean, label='RFM ARD each it', marker='o', linewidth=2, color='peru')
    plt.fill_between(list_n, nlpd_train_rfm_ARD_each_iter_mean - nlpd_train_rfm_ARD_each_iter_std, nlpd_train_rfm_ARD_each_iter_mean + nlpd_train_rfm_ARD_each_iter_std, alpha=0.2, color='peru')
    plt.xlabel('Number of training points n', fontsize=14, fontweight='bold')
    plt.ylabel('Train NLPD', fontsize=14, fontweight='bold')
    plt.title(f'Train Negative Log Predictive Density vs Number of Training Points (d={dim})', fontsize=16, fontweight='bold')
    plt.xticks(fontsize=12)
    plt.yticks(fontsize=12)
    plt.legend()
    plt.grid(True, which="both", ls="--", linewidth=0.5)
    plt.savefig(fr'src\Fig\behave_over_iteration\{folder_save}\nlpd_train_d{dim}.png')
    plt.close()

    plt.figure(figsize=(12, 8))
    plt.plot(list_n, nlpd_gp_full_mean, label='GP Full', marker='o', linewidth=2, color='blue')
    plt.fill_between(list_n, nlpd_gp_full_mean - nlpd_gp_full_std, nlpd_gp_full_mean + nlpd_gp_full_std, alpha=0.2, color='blue')
    plt.plot(list_n, nlpd_gp_mean, label='GP', marker='o', linewidth=2, color='violet')
    plt.fill_between(list_n, nlpd_gp_mean - nlpd_gp_std, nlpd_gp_mean + nlpd_gp_std, alpha=0.2, color='violet')
    plt.plot(list_n, nlpd_rfm_ARD_mean, label='RFM ARD end', marker='o', linewidth=2, color='green')
    plt.fill_between(list_n, nlpd_rfm_ARD_mean - nlpd_rfm_ARD_std, nlpd_rfm_ARD_mean + nlpd_rfm_ARD_std, alpha=0.2, color='green')
    plt.plot(list_n, nlpd_rfm_mean, label='RFM no ARD', marker='o', linewidth=2, color='red')
    plt.fill_between(list_n, nlpd_rfm_mean - nlpd_rfm_std, nlpd_rfm_mean + nlpd_rfm_std, alpha=0.2, color='red')
    plt.plot(list_n, nlpd_rfm_ARD_each_iter_mean, label='RFM ARD each it', marker='o', linewidth=2, color='peru')
    plt.fill_between(list_n, nlpd_rfm_ARD_each_iter_mean - nlpd_rfm_ARD_each_iter_std, nlpd_rfm_ARD_each_iter_mean + nlpd_rfm_ARD_each_iter_std, alpha=0.2, color='peru')
    plt.xlabel('Number of training points n', fontsize=14, fontweight='bold')
    plt.ylabel('Test NLPD', fontsize=14, fontweight='bold')
    plt.title(f'Test Negative Log Predictive Density vs Number of Training Points (d={dim})', fontsize=16, fontweight='bold')
    plt.xticks(fontsize=12)
    plt.yticks(fontsize=12)
    plt.legend()
    plt.grid(True, which="both", ls="--", linewidth=0.5)
    plt.savefig(fr'src\Fig\behave_over_iteration\{folder_save}\nlpd_test_d{dim}.png')
    plt.close()

    plt.figure(figsize=(12, 8))
    plt.plot(list_n, coverage_gp_full_mean, label='GP Full', marker='o', linewidth=2, color='blue')
    plt.fill_between(list_n, coverage_gp_full_mean - coverage_gp_full_std, coverage_gp_full_mean + coverage_gp_full_std, alpha=0.2, color='blue')
    plt.plot(list_n, coverage_gp_mean, label='GP', marker='o', linewidth=2, color='violet')
    plt.fill_between(list_n, coverage_gp_mean - coverage_gp_std, coverage_gp_mean + coverage_gp_std, alpha=0.2, color='violet')
    plt.plot(list_n, coverage_rfm_ARD_mean, label='RFM ARD end', marker='o', linewidth=2, color='green')
    plt.fill_between(list_n, coverage_rfm_ARD_mean - coverage_rfm_ARD_std, coverage_rfm_ARD_mean + coverage_rfm_ARD_std, alpha=0.2, color='green')
    plt.plot(list_n, coverage_rfm_mean, label='RFM no ARD', marker='o', linewidth=2, color='red')
    plt.fill_between(list_n, coverage_rfm_mean - coverage_rfm_std, coverage_rfm_mean + coverage_rfm_std, alpha=0.2, color='red')
    plt.plot(list_n, coverage_rfm_ARD_each_iter_mean, label='RFM ARD each it', marker='o', linewidth=2, color='peru')
    plt.fill_between(list_n, coverage_rfm_ARD_each_iter_mean - coverage_rfm_ARD_each_iter_std, coverage_rfm_ARD_each_iter_mean + coverage_rfm_ARD_each_iter_std, alpha=0.2, color='peru')
    plt.xlabel('Number of training points n', fontsize=14, fontweight='bold')
    plt.ylabel('Quantile Coverage Error (95%)', fontsize=14, fontweight='bold')
    plt.title(f'Coverage (QCE 95%) vs Number of Training Points (d={dim})', fontsize=16, fontweight='bold')
    plt.xticks(fontsize=12)
    plt.yticks(fontsize=12)
    plt.legend()
    plt.grid(True, which="both", ls="--", linewidth=0.5)
    plt.savefig(fr'src\Fig\behave_over_iteration\{folder_save}\coverage_d{dim}.png')
    plt.close()