from utils import  create_synth_joint, K_mah, RFM, train_gp, gp_posterior_latent, gaussian_wasserstein2, get_gpy_model, apply_var_scale_to_model, nlpd_and_coverage, cov_shape_metrics
import numpy as np
import matplotlib.pyplot as plt
import torch
import gpytorch
import os

# list_dim = [2,15,3,4,5,7,10]

list_dim = [2,10,3,15,7,4]

list_seed = [0, 1, 2, 3, 4]
T_gp = 350

list_n = [5,10,20,30,40,50,75,100,125,150,200,250,300,500,700,900,1000]

# list_n = [50,700]

test_n = 500

folder_save = 'wasserstein_test_500_2'

if not os.path.exists(fr'src\Fig\behave_over_iteration\{folder_save}'):
    os.makedirs(fr'src\Fig\behave_over_iteration\{folder_save}')
else:
    input(f"Folder src\Fig\behave_over_iteration\{folder_save} already exists. Press Enter to continue and overwrite, or Ctrl+C to abort.")
if not os.path.exists(fr'src\RFM_behaviour\Data\{folder_save}'):
    os.makedirs(fr'src\RFM_behaviour\Data\{folder_save}')
else:
    input(f"Folder src\RFM_behaviour\Data\{folder_save} already exists. Press Enter to continue and overwrite, or Ctrl+C to abort.")

def calibrate_variance_scalar(y, mu, var_pred, eps=1e-12):
    y, mu, var_pred = np.ravel(y), np.ravel(mu), np.ravel(var_pred)
    c = np.mean((y-mu)**2) / max(np.mean(var_pred), eps)
    return float(max(c, 1e-6))


for dim in list_dim:

    list_bures_distance_gp_full = []
    list_mean_distance_gp_full = []
    list_wasserstein_distance_gp_full = []
    list_rmse_test_gp_full = []
    list_nlpd_gp_full = []
    list_coverage_gp_full = []
    list_delta_logdet_gp_full = []
    list_trace_ratio_gp_full = []

    list_bures_distance_gp = []
    list_mean_distance_gp = []
    list_wasserstein_distance_gp = []
    list_rmse_test_gp = []
    list_nlpd_gp = []
    list_coverage_gp = []
    list_delta_logdet_gp = []
    list_trace_ratio_gp = []

    list_bures_distance_rfm_ARD = []
    list_mean_distance_rfm_ARD = []
    list_wasserstein_distance_rfm_ARD = []
    list_rmse_test_rfm_ARD = []
    list_nlpd_rfm_ARD = []
    list_coverage_rfm_ARD = []
    list_delta_logdet_rfm_ARD = []
    list_trace_ratio_rfm_ARD = []

    list_bures_distance_rfm = []
    list_mean_distance_rfm = []
    list_wasserstein_distance_rfm = []
    list_rmse_test_rfm = []
    list_nlpd_rfm = []
    list_coverage_rfm = []
    list_delta_logdet_rfm = []
    list_trace_ratio_rfm = []

    rmse_test_realK_allseeds = []

    for seed in list_seed:
        # print(f"Seed {seed}")
        torch.manual_seed(seed)
        np.random.seed(seed)
        
        for n in list_n:
            print(f"Seed {seed}, n={n}, dim={dim}")
            # create the train and test data outside the loop with the highest n, then just select the first n points for each n in list_n
            X_train_rot_full, y_train_rot_full, X_test_rot, y_test_rot, M_true_rot, mu_te_rot, z_train_rot, z_test_rot = create_synth_joint(
                n=n, d=dim, m_test=test_n, gamma=1, var=1.0, rotate=True, seed=seed
            )

            K_true_rot = K_mah(X1=X_train_rot_full, X2=X_train_rot_full, M=M_true_rot, gamma=1, var=1.0)  

            X_train = X_train_rot_full
            y_train = y_train_rot_full

            rfm_model_ARD = RFM(
                            X_train=X_train, y_train=y_train.flatten(), T=3, norm_control=False, gamma=1.0, eps=1e-3, lam=1e-3, K_true=None, baseline=False, ARD=True, alignf=False, y_train_full=None, each_iter=True, M_true=M_true_rot
                        )

            rfm_model_ARD.fit()

            rfm_model = RFM(
                            X_train=X_train, y_train=y_train.flatten(), T=3, norm_control=False, gamma=1.0, eps=1e-3, lam=1e-3, K_true=None, baseline=False, ARD=False, alignf=False, y_train_full=None, each_iter=False, M_true=M_true_rot
                        )

            rfm_model.fit()

            list_rmse_test_rfm_ARD.append(rfm_model_ARD.rmse(X_test_rot, y_test_rot.flatten()))
            list_rmse_test_rfm.append(rfm_model.rmse(X_test_rot, y_test_rot.flatten()))

            model_gp_rot_full, likelihood_rot_full, K_gp_rot_full, _, M_gp_rot_full, gamma_gp_rot_full, _, _, _, _, _ = train_gp(
                    T=T_gp, X_train=torch.tensor(X_train, dtype=torch.float64), y_train=torch.tensor(y_train, dtype=torch.float64), X_test=None, y_test=None, full_metric=True,K_true=None, M_true=None
                )

            model_gp_rot, likelihood_rot, K_gp_rot, _, M_gp_rot, gamma_gp_rot, _, _, _, _, _ = train_gp(
                    T=T_gp, X_train=torch.tensor(X_train, dtype=torch.float64), y_train=torch.tensor(y_train, dtype=torch.float64), X_test=None, y_test=None, full_metric=False,K_true=None, M_true=None
                )
            
            model_gp_rot.eval(); likelihood_rot.eval(); model_gp_rot_full.eval(); likelihood_rot_full.eval()
            with torch.no_grad(), gpytorch.settings.fast_pred_var():
                pred_rot_full = likelihood_rot_full(model_gp_rot_full(torch.tensor(X_test_rot, dtype=torch.float64)))
                pred_rot = likelihood_rot(model_gp_rot(torch.tensor(X_test_rot, dtype=torch.float64)))

            list_rmse_test_gp_full.append(torch.sqrt(torch.mean((pred_rot_full.mean - torch.tensor(y_test_rot.flatten(), dtype=torch.float64))**2)).item())
            list_rmse_test_gp.append(torch.sqrt(torch.mean((pred_rot.mean - torch.tensor(y_test_rot.flatten(), dtype=torch.float64))**2)).item())

            real_gp_model, real_gp_likelihood = get_gpy_model(
                Xtr=X_train, ytr=y_train.flatten(), gamma_=1.0, var_=1.0, no_noise=True, M_=M_true_rot, kernel_type='MahalanobisLaplace'
            )

            gp_rfm_ARD, likelihood_rfm_ARD = get_gpy_model(
                Xtr=X_train, ytr=y_train.flatten(), gamma_=rfm_model_ARD.gamma, var_=1.0, no_noise=False, M_=rfm_model_ARD.M_rfm, kernel_type='MahalanobisLaplace'
            )

            gp_rfm, likelihood_rfm = get_gpy_model(
                Xtr=X_train, ytr=y_train.flatten(), gamma_=rfm_model.gamma, var_=1.0, no_noise=False, M_=rfm_model.M_rfm, kernel_type='MahalanobisLaplace'
            )


            mu_gp_rot_full, S_gp_rot_full = gp_posterior_latent(model_gp_rot_full, torch.tensor(X_test_rot, dtype=torch.float64))
            mu_gp_rot, S_gp_rot = gp_posterior_latent(model_gp_rot, torch.tensor(X_test_rot, dtype=torch.float64))
            mu_real_gp, S_real_gp = gp_posterior_latent(real_gp_model, torch.tensor(X_test_rot, dtype=torch.float64))
            mu_gp_rfm_ARD, S_gp_rfm_ARD = gp_posterior_latent(gp_rfm_ARD, torch.tensor(X_test_rot, dtype=torch.float64))
            mu_gp_rfm, S_gp_rfm = gp_posterior_latent(gp_rfm, torch.tensor(X_test_rot, dtype=torch.float64))

            # c_gp = calibrate_variance_scalar(y_test_rot.flatten(), mu_gp_rot.detach().numpy().flatten(), S_gp_rot.diagonal().detach().numpy().flatten())
            # c_rfm = calibrate_variance_scalar(y_test_rot.flatten(), mu_gp_rfm.detach().numpy().flatten(), S_gp_rfm.diagonal().detach().numpy().flatten())
            # c_rfm_ARD = calibrate_variance_scalar(y_test_rot.flatten(), mu_gp_rfm_ARD.detach().numpy().flatten(), S_gp_rfm_ARD.diagonal().detach().numpy().flatten())
            # c_gp_full = calibrate_variance_scalar(y_test_rot.flatten(), mu_gp_rot_full.detach().numpy().flatten(), S_gp_rot_full.diagonal().detach().numpy().flatten())

            # apply_var_scale_to_model(model_gp_rot, c_gp); apply_var_scale_to_model(gp_rfm, c_rfm); apply_var_scale_to_model(gp_rfm_ARD, c_rfm_ARD); apply_var_scale_to_model(model_gp_rot_full, c_gp_full)

            # mu_gp_rot_full, S_gp_rot_full = gp_posterior_latent(model_gp_rot_full, torch.tensor(X_test_rot, dtype=torch.float64))
            # mu_gp_rot, S_gp_rot = gp_posterior_latent(model_gp_rot, torch.tensor(X_test_rot, dtype=torch.float64))
            # mu_real_gp, S_real_gp = gp_posterior_latent(real_gp_model, torch.tensor(X_test_rot, dtype=torch.float64))
            # mu_gp_rfm_ARD, S_gp_rfm_ARD = gp_posterior_latent(gp_rfm_ARD, torch.tensor(X_test_rot, dtype=torch.float64))
            # mu_gp_rfm, S_gp_rfm = gp_posterior_latent(gp_rfm, torch.tensor(X_test_rot, dtype=torch.float64))

            W2_gp_rot_full, trace_term_gp_rot_full, diff2_gp_rot_full = gaussian_wasserstein2(mu_real_gp, S_real_gp, mu_gp_rot_full, S_gp_rot_full)
            W2_gp_rot, trace_term_gp_rot, diff2_gp_rot = gaussian_wasserstein2(mu_real_gp, S_real_gp, mu_gp_rot, S_gp_rot)
            W2_rfm_ARD, trace_term_rfm_ARD, diff2_rfm_ARD = gaussian_wasserstein2(mu_real_gp, S_real_gp, mu_gp_rfm_ARD, S_gp_rfm_ARD)
            W2_rfm, trace_term_rfm, diff2_rfm = gaussian_wasserstein2(mu_real_gp, S_real_gp, mu_gp_rfm, S_gp_rfm)

            # get the values and append to lists
            W2_gp_rot_full = W2_gp_rot_full.item(); trace_term_gp_rot_full = trace_term_gp_rot_full.item(); diff2_gp_rot_full = diff2_gp_rot_full.item()
            W2_gp_rot = W2_gp_rot.item(); trace_term_gp_rot = trace_term_gp_rot.item(); diff2_gp_rot = diff2_gp_rot.item()
            W2_rfm_ARD = W2_rfm_ARD.item(); trace_term_rfm_ARD = trace_term_rfm_ARD.item(); diff2_rfm_ARD = diff2_rfm_ARD.item()
            W2_rfm = W2_rfm.item(); trace_term_rfm = trace_term_rfm.item(); diff2_rfm = diff2_rfm.item()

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


            list_wasserstein_distance_gp_full.append(W2_gp_rot_full)
            list_mean_distance_gp_full.append(diff2_gp_rot_full)
            list_wasserstein_distance_gp.append(W2_gp_rot)
            list_mean_distance_gp.append(diff2_gp_rot)
            list_wasserstein_distance_rfm_ARD.append(W2_rfm_ARD)
            list_mean_distance_rfm_ARD.append(diff2_rfm_ARD)
            list_wasserstein_distance_rfm.append(W2_rfm)
            list_mean_distance_rfm.append(diff2_rfm)
            list_bures_distance_gp_full.append(trace_term_gp_rot_full)
            list_bures_distance_gp.append(trace_term_gp_rot)
            list_bures_distance_rfm_ARD.append(trace_term_rfm_ARD)
            list_bures_distance_rfm.append(trace_term_rfm)

            nlpd_gp_full, coverage_gp_full = nlpd_and_coverage(y_true=y_test_rot.flatten(), mu_pred=mu_gp_rot_full.detach().numpy().flatten(), var_pred=S_gp_rot_full.diagonal().detach().numpy())
            delta_logdet_gp_full, trace_ratio_gp_full = cov_shape_metrics(S_pred=S_gp_rot_full.detach().numpy(), S_true=S_real_gp.detach().numpy())
            list_nlpd_gp_full.append(nlpd_gp_full)
            list_coverage_gp_full.append(coverage_gp_full)
            list_delta_logdet_gp_full.append(delta_logdet_gp_full)
            list_trace_ratio_gp_full.append(trace_ratio_gp_full)

            nlpd_gp, coverage_gp = nlpd_and_coverage(y_true=y_test_rot.flatten(), mu_pred=mu_gp_rot.detach().numpy().flatten(), var_pred=S_gp_rot.diagonal().detach().numpy())
            delta_logdet_gp, trace_ratio_gp = cov_shape_metrics(S_pred=S_gp_rot.detach().numpy(), S_true=S_real_gp.detach().numpy())
            list_nlpd_gp.append(nlpd_gp)
            list_coverage_gp.append(coverage_gp)
            list_delta_logdet_gp.append(delta_logdet_gp)
            list_trace_ratio_gp.append(trace_ratio_gp)
            
            nlpd_rfm_ARD, coverage_rfm_ARD = nlpd_and_coverage(y_true=y_test_rot.flatten(), mu_pred=mu_gp_rfm_ARD.detach().numpy().flatten(), var_pred=S_gp_rfm_ARD.diagonal().detach().numpy())
            delta_logdet_rfm_ARD, trace_ratio_rfm_ARD = cov_shape_metrics(S_pred=S_gp_rfm_ARD.detach().numpy(), S_true=S_real_gp.detach().numpy())
            list_nlpd_rfm_ARD.append(nlpd_rfm_ARD)
            list_coverage_rfm_ARD.append(coverage_rfm_ARD)
            list_delta_logdet_rfm_ARD.append(delta_logdet_rfm_ARD)
            list_trace_ratio_rfm_ARD.append(trace_ratio_rfm_ARD)

            nlpd_rfm, coverage_rfm = nlpd_and_coverage(y_true=y_test_rot.flatten(), mu_pred=mu_gp_rfm.detach().numpy().flatten(), var_pred=S_gp_rfm.diagonal().detach().numpy())
            delta_logdet_rfm, trace_ratio_rfm = cov_shape_metrics(S_pred=S_gp_rfm.detach().numpy(), S_true=S_real_gp.detach().numpy())
            list_nlpd_rfm.append(nlpd_rfm)
            list_coverage_rfm.append(coverage_rfm)
            list_delta_logdet_rfm.append(delta_logdet_rfm)
            list_trace_ratio_rfm.append(trace_ratio_rfm)

    # save the data for plotting later
    np.savez(fr'src\RFM_behaviour\Data\{folder_save}\wasserstein_metric_data_d{dim}.npz',
            list_n=list_n,
            dim=dim,
            bures_gp_full_np =  np.array(list_bures_distance_gp_full).reshape(len(list_seed), len(list_n)),
            mean_gp_full_np =  np.array(list_mean_distance_gp_full).reshape(len(list_seed), len(list_n)),
            wasserstein_gp_full_np =  np.array(list_wasserstein_distance_gp_full).reshape(len(list_seed), len(list_n)),
            rmse_test_gp_full_np = np.array(list_rmse_test_gp_full).reshape(len(list_seed), len(list_n)),
            bures_gp_np =  np.array(list_bures_distance_gp).reshape(len(list_seed), len(list_n)),
            mean_gp_np =  np.array(list_mean_distance_gp).reshape(len(list_seed), len(list_n)),
            wasserstein_gp_np =  np.array(list_wasserstein_distance_gp).reshape(len(list_seed), len(list_n)),
            rmse_test_gp_np = np.array(list_rmse_test_gp).reshape(len(list_seed), len(list_n)),
            bures_rfm_ARD_np =  np.array(list_bures_distance_rfm_ARD).reshape(len(list_seed), len(list_n)),
            mean_rfm_ARD_np =  np.array(list_mean_distance_rfm_ARD).reshape(len(list_seed), len(list_n)),
            wasserstein_rfm_ARD_np =  np.array(list_wasserstein_distance_rfm_ARD).reshape(len(list_seed), len(list_n)),
            rmse_test_rfm_ARD_np = np.array(list_rmse_test_rfm_ARD).reshape(len(list_seed), len(list_n)),
            bures_rfm_np =  np.array(list_bures_distance_rfm).reshape(len(list_seed), len(list_n)),
            mean_rfm_np =  np.array(list_mean_distance_rfm).reshape(len(list_seed), len(list_n)),
            wasserstein_rfm_np =  np.array(list_wasserstein_distance_rfm).reshape(len(list_seed), len(list_n)),
            rmse_test_rfm_np = np.array(list_rmse_test_rfm).reshape(len(list_seed), len(list_n)),
            nlpd_gp_full_np =  np.array(list_nlpd_gp_full).reshape(len(list_seed), len(list_n)),
            coverage_gp_full_np =  np.array(list_coverage_gp_full).reshape(len(list_seed), len(list_n)),
            delta_logdet_gp_full_np =  np.array(list_delta_logdet_gp_full).reshape(len(list_seed), len(list_n)),
            trace_ratio_gp_full_np =  np.array(list_trace_ratio_gp_full).reshape(len(list_seed), len(list_n)),
            nlpd_gp_np =  np.array(list_nlpd_gp).reshape(len(list_seed), len(list_n)),
            coverage_gp_np =  np.array(list_coverage_gp).reshape(len(list_seed), len(list_n)),
            delta_logdet_gp_np =  np.array(list_delta_logdet_gp).reshape(len(list_seed), len(list_n)),
            trace_ratio_gp_np =  np.array(list_trace_ratio_gp).reshape(len(list_seed), len(list_n)),
            nlpd_rfm_ARD_np =  np.array(list_nlpd_rfm_ARD).reshape(len(list_seed), len(list_n)),
            coverage_rfm_ARD_np =  np.array(list_coverage_rfm_ARD).reshape(len(list_seed), len(list_n)),
            delta_logdet_rfm_ARD_np =  np.array(list_delta_logdet_rfm_ARD).reshape(len(list_seed), len(list_n)),
            trace_ratio_rfm_ARD_np =  np.array(list_trace_ratio_rfm_ARD).reshape(len(list_seed), len(list_n)),
            nlpd_rfm_np =  np.array(list_nlpd_rfm).reshape(len(list_seed), len(list_n)),
            coverage_rfm_np =  np.array(list_coverage_rfm).reshape(len(list_seed), len(list_n)),
            delta_logdet_rfm_np =  np.array(list_delta_logdet_rfm).reshape(len(list_seed), len(list_n)),
            trace_ratio_rfm_np =  np.array(list_trace_ratio_rfm).reshape(len(list_seed), len(list_n)),
            rmse_test_realK_allseeds = np.array(rmse_test_realK_allseeds)
            )
    bures_gp_np = np.array(list_bures_distance_gp).reshape(len(list_seed), len(list_n))
    bures_gp_mean_np = bures_gp_np.mean(axis=0)
    bures_gp_std_np = bures_gp_np.std(axis=0)
    mean_gp_np = np.array(list_mean_distance_gp).reshape(len(list_seed), len(list_n))
    mean_gp_mean_np = mean_gp_np.mean(axis=0)
    mean_gp_std_np = mean_gp_np.std(axis=0)
    wasserstein_gp_np = np.array(list_wasserstein_distance_gp).reshape(len(list_seed), len(list_n))
    wasserstein_gp_mean_np = wasserstein_gp_np.mean(axis=0)
    wasserstein_gp_std_np = wasserstein_gp_np.std(axis=0)
    rmse_test_gp_np = np.array(list_rmse_test_gp).reshape(len(list_seed), len(list_n))
    rmse_test_gp_mean_np = rmse_test_gp_np.mean(axis=0)
    rmse_test_gp_std_np = rmse_test_gp_np.std(axis=0)

    bures_gp_full_np = np.array(list_bures_distance_gp_full).reshape(len(list_seed), len(list_n))
    bures_gp_full_mean_np = bures_gp_full_np.mean(axis=0)
    bures_gp_full_std_np = bures_gp_full_np.std(axis=0)
    mean_gp_full_np = np.array(list_mean_distance_gp_full).reshape(len(list_seed), len(list_n))
    mean_gp_full_mean_np = mean_gp_full_np.mean(axis=0)
    mean_gp_full_std_np = mean_gp_full_np.std(axis=0)
    wasserstein_gp_full_np = np.array(list_wasserstein_distance_gp_full).reshape(len(list_seed), len(list_n))
    wasserstein_gp_full_mean_np = wasserstein_gp_full_np.mean(axis=0)
    wasserstein_gp_full_std_np = wasserstein_gp_full_np.std(axis=0)
    rmse_test_gp_full_np = np.array(list_rmse_test_gp_full).reshape(len(list_seed), len(list_n))
    rmse_test_gp_full_mean_np = rmse_test_gp_full_np.mean(axis=0)
    rmse_test_gp_full_std_np = rmse_test_gp_full_np.std(axis=0)

    bures_rfm_ARD_np = np.array(list_bures_distance_rfm_ARD).reshape(len(list_seed), len(list_n))
    bures_rfm_ARD_mean_np = bures_rfm_ARD_np.mean(axis=0)
    bures_rfm_ARD_std_np = bures_rfm_ARD_np.std(axis=0)
    mean_rfm_ARD_np = np.array(list_mean_distance_rfm_ARD).reshape(len(list_seed), len(list_n))
    mean_rfm_ARD_mean_np = mean_rfm_ARD_np.mean(axis=0)
    mean_rfm_ARD_std_np = mean_rfm_ARD_np.std(axis=0)
    wasserstein_rfm_ARD_np = np.array(list_wasserstein_distance_rfm_ARD).reshape(len(list_seed), len(list_n))
    wasserstein_rfm_ARD_mean_np = wasserstein_rfm_ARD_np.mean(axis=0)
    wasserstein_rfm_ARD_std_np = wasserstein_rfm_ARD_np.std(axis=0)
    rmse_test_rfm_ARD_np = np.array(list_rmse_test_rfm_ARD).reshape(len(list_seed), len(list_n))
    rmse_test_rfm_ARD_mean_np = rmse_test_rfm_ARD_np.mean(axis=0)
    rmse_test_rfm_ARD_std_np = rmse_test_rfm_ARD_np.std(axis=0)

    bures_rfm_np = np.array(list_bures_distance_rfm).reshape(len(list_seed), len(list_n))
    bures_rfm_mean_np = bures_rfm_np.mean(axis=0)
    bures_rfm_std_np = bures_rfm_np.std(axis=0)
    mean_rfm_np = np.array(list_mean_distance_rfm).reshape(len(list_seed), len(list_n))
    mean_rfm_mean_np = mean_rfm_np.mean(axis=0)
    mean_rfm_std_np = mean_rfm_np.std(axis=0)   
    wasserstein_rfm_np = np.array(list_wasserstein_distance_rfm).reshape(len(list_seed), len(list_n))
    wasserstein_rfm_mean_np = wasserstein_rfm_np.mean(axis=0)
    wasserstein_rfm_std_np = wasserstein_rfm_np.std(axis=0)
    rmse_test_rfm_np = np.array(list_rmse_test_rfm).reshape(len(list_seed), len(list_n))
    rmse_test_rfm_mean_np = rmse_test_rfm_np.mean(axis=0)
    rmse_test_rfm_std_np = rmse_test_rfm_np.std(axis=0)

    nlpd_gp_full_np = np.array(list_nlpd_gp_full).reshape(len(list_seed), len(list_n))
    nlpd_gp_full_mean_np = nlpd_gp_full_np.mean(axis=0)
    nlpd_gp_full_std_np = nlpd_gp_full_np.std(axis=0)
    coverage_gp_full_np = np.array(list_coverage_gp_full).reshape(len(list_seed), len(list_n))
    coverage_gp_full_mean_np = coverage_gp_full_np.mean(axis=0)
    coverage_gp_full_std_np = coverage_gp_full_np.std(axis=0)
    delta_logdet_gp_full_np = np.array(list_delta_logdet_gp_full).reshape(len(list_seed), len(list_n))
    delta_logdet_gp_full_mean_np = delta_logdet_gp_full_np.mean(axis=0)
    delta_logdet_gp_full_std_np = delta_logdet_gp_full_np.std(axis=0)
    trace_ratio_gp_full_np = np.array(list_trace_ratio_gp_full).reshape(len(list_seed), len(list_n))
    trace_ratio_gp_full_mean_np = trace_ratio_gp_full_np.mean(axis=0)
    trace_ratio_gp_full_std_np = trace_ratio_gp_full_np.std(axis=0)

    nlpd_gp_np = np.array(list_nlpd_gp).reshape(len(list_seed), len(list_n))
    nlpd_gp_mean_np = nlpd_gp_np.mean(axis=0)
    nlpd_gp_std_np = nlpd_gp_np.std(axis=0)
    coverage_gp_np = np.array(list_coverage_gp).reshape(len(list_seed), len(list_n))
    coverage_gp_mean_np = coverage_gp_np.mean(axis=0)
    coverage_gp_std_np = coverage_gp_np.std(axis=0)
    delta_logdet_gp_np = np.array(list_delta_logdet_gp).reshape(len(list_seed), len(list_n))
    delta_logdet_gp_mean_np = delta_logdet_gp_np.mean(axis=0)
    delta_logdet_gp_std_np = delta_logdet_gp_np.std(axis=0)
    trace_ratio_gp_np = np.array(list_trace_ratio_gp).reshape(len(list_seed), len(list_n))
    trace_ratio_gp_mean_np = trace_ratio_gp_np.mean(axis=0)
    trace_ratio_gp_std_np = trace_ratio_gp_np.std(axis=0)

    nlpd_rfm_ARD_np = np.array(list_nlpd_rfm_ARD).reshape(len(list_seed), len(list_n))
    nlpd_rfm_ARD_mean_np = nlpd_rfm_ARD_np.mean(axis=0)
    nlpd_rfm_ARD_std_np = nlpd_rfm_ARD_np.std(axis=0)
    coverage_rfm_ARD_np = np.array(list_coverage_rfm_ARD).reshape(len(list_seed), len(list_n))
    coverage_rfm_ARD_mean_np = coverage_rfm_ARD_np.mean(axis=0)
    coverage_rfm_ARD_std_np = coverage_rfm_ARD_np.std(axis=0)
    delta_logdet_rfm_ARD_np = np.array(list_delta_logdet_rfm_ARD).reshape(len(list_seed), len(list_n))
    delta_logdet_rfm_ARD_mean_np = delta_logdet_rfm_ARD_np.mean(axis=0)
    delta_logdet_rfm_ARD_std_np = delta_logdet_rfm_ARD_np.std(axis=0)
    trace_ratio_rfm_ARD_np = np.array(list_trace_ratio_rfm_ARD).reshape(len(list_seed), len(list_n))
    trace_ratio_rfm_ARD_mean_np = trace_ratio_rfm_ARD_np.mean(axis=0)
    trace_ratio_rfm_ARD_std_np = trace_ratio_rfm_ARD_np.std(axis=0)

    nlpd_rfm_np = np.array(list_nlpd_rfm).reshape(len(list_seed), len(list_n))
    nlpd_rfm_mean_np = nlpd_rfm_np.mean(axis=0) 
    nlpd_rfm_std_np = nlpd_rfm_np.std(axis=0)
    coverage_rfm_np = np.array(list_coverage_rfm).reshape(len(list_seed), len(list_n))
    coverage_rfm_mean_np = coverage_rfm_np.mean(axis=0)
    coverage_rfm_std_np = coverage_rfm_np.std(axis=0)   
    delta_logdet_rfm_np = np.array(list_delta_logdet_rfm).reshape(len(list_seed), len(list_n))
    delta_logdet_rfm_mean_np = delta_logdet_rfm_np.mean(axis=0)
    delta_logdet_rfm_std_np = delta_logdet_rfm_np.std(axis=0)
    trace_ratio_rfm_np = np.array(list_trace_ratio_rfm).reshape(len(list_seed), len(list_n))
    trace_ratio_rfm_mean_np = trace_ratio_rfm_np.mean(axis=0)
    trace_ratio_rfm_std_np = trace_ratio_rfm_np.std(axis=0)

    rmse_test_realK_allseeds_np = np.array(rmse_test_realK_allseeds).reshape(len(list_seed), len(list_n))
    rmse_test_realK_mean_np = rmse_test_realK_allseeds_np.mean(axis=0)
    rmse_test_realK_std_np = rmse_test_realK_allseeds_np.std(axis=0)

    plt.figure(figsize=(12, 8))
    plt.plot(list_n, bures_gp_full_mean_np, label='GP Full', marker='o', color='blue', linewidth=2)
    plt.fill_between(list_n, bures_gp_full_mean_np - bures_gp_full_std_np, bures_gp_full_mean_np + bures_gp_full_std_np, alpha=0.2, color='blue')
    plt.plot(list_n, bures_gp_mean_np, label='GP', marker='o', color='violet', linewidth=2)
    plt.fill_between(list_n, bures_gp_mean_np - bures_gp_std_np, bures_gp_mean_np + bures_gp_std_np, alpha=0.2, color='violet')
    plt.plot(list_n, bures_rfm_ARD_mean_np, label='RFM ARD', marker='o', color='green', linewidth=2)
    plt.fill_between(list_n, bures_rfm_ARD_mean_np - bures_rfm_ARD_std_np, bures_rfm_ARD_mean_np + bures_rfm_ARD_std_np, alpha=0.2, color='green')
    plt.plot(list_n, bures_rfm_mean_np, label='RFM no ARD', marker='o', color='red', linewidth=2)
    plt.fill_between(list_n, bures_rfm_mean_np - bures_rfm_std_np, bures_rfm_mean_np + bures_rfm_std_np, alpha=0.2, color='red')
    plt.xlabel('Number of training points n', fontweight='bold', fontsize=14)
    plt.ylabel('Covariance Term', fontweight='bold', fontsize=14)
    plt.title(f'Covariance Term vs Number of Training Points (d={dim})', fontweight='bold', fontsize=16)
    plt.xticks(fontsize=12)
    plt.yticks(fontsize=12)
    plt.legend()
    plt.yscale('log')
    plt.grid(True, which="both", ls="--", linewidth=0.5)
    plt.savefig(fr'src\Fig\behave_over_iteration\{folder_save}\cov_term_d{dim}.png')
    plt.close()


    plt.figure(figsize=(12, 8))
    plt.plot(list_n, mean_gp_full_mean_np, label='GP Full', marker='o', linewidth=2, color='blue')
    plt.fill_between(list_n, mean_gp_full_mean_np - mean_gp_full_std_np, mean_gp_full_mean_np + mean_gp_full_std_np, alpha=0.2, color='blue')
    plt.plot(list_n, mean_gp_mean_np, label='GP', marker='o', linewidth=2, color='violet')
    plt.fill_between(list_n, mean_gp_mean_np - mean_gp_std_np, mean_gp_mean_np + mean_gp_std_np, alpha=0.2, color='violet')
    plt.plot(list_n, mean_rfm_ARD_mean_np, label='RFM ARD', marker='o', linewidth=2, color='green')
    plt.fill_between(list_n, mean_rfm_ARD_mean_np - mean_rfm_ARD_std_np, mean_rfm_ARD_mean_np + mean_rfm_ARD_std_np, alpha=0.2, color='green')
    plt.plot(list_n, mean_rfm_mean_np, label='RFM no ARD', marker='o', linewidth=2, color='red')
    plt.fill_between(list_n, mean_rfm_mean_np - mean_rfm_std_np, mean_rfm_mean_np + mean_rfm_std_np, alpha=0.2, color='red')
    plt.xlabel('Number of training points n', fontsize=14, fontweight='bold')
    plt.ylabel('Mean Term', fontsize=14, fontweight='bold')
    plt.title(f'Mean Term vs Number of Training Points (d={dim})', fontsize=16, fontweight='bold')
    plt.xticks(fontsize=12)
    plt.yticks(fontsize=12)
    plt.legend()
    plt.grid(True, which="both", ls="--", linewidth=0.5)
    plt.yscale('log')
    plt.savefig(fr'src\Fig\behave_over_iteration\{folder_save}\mean_term_d{dim}.png')
    plt.close() 

    plt.figure(figsize=(12, 8))
    plt.plot(list_n, wasserstein_gp_full_mean_np, label='GP Full', marker='o', linewidth=2, color='blue')
    plt.fill_between(list_n, wasserstein_gp_full_mean_np - wasserstein_gp_full_std_np, wasserstein_gp_full_mean_np + wasserstein_gp_full_std_np, alpha=0.2, color='blue')
    plt.plot(list_n, wasserstein_gp_mean_np, label='GP', marker='o', linewidth=2, color='violet')
    plt.fill_between(list_n, wasserstein_gp_mean_np - wasserstein_gp_std_np, wasserstein_gp_mean_np + wasserstein_gp_std_np, alpha=0.2, color='violet')
    plt.plot(list_n, wasserstein_rfm_ARD_mean_np, label='RFM ARD', marker='o', linewidth=2, color='green')
    plt.fill_between(list_n, wasserstein_rfm_ARD_mean_np - wasserstein_rfm_ARD_std_np, wasserstein_rfm_ARD_mean_np + wasserstein_rfm_ARD_std_np, alpha=0.2, color='green')
    plt.plot(list_n, wasserstein_rfm_mean_np, label='RFM no ARD', marker='o', linewidth=2, color='red')
    plt.fill_between(list_n, wasserstein_rfm_mean_np - wasserstein_rfm_std_np, wasserstein_rfm_mean_np + wasserstein_rfm_std_np, alpha=0.2, color='red')
    plt.xlabel('Number of training points n', fontsize=14, fontweight='bold')
    plt.ylabel('Wasserstein Distance', fontsize=14, fontweight='bold')
    plt.title(f'Wasserstein Distance vs Number of Training Points (d={dim})', fontsize=16, fontweight='bold')
    plt.xticks(fontsize=12)
    plt.yticks(fontsize=12)
    plt.legend()
    plt.grid(True, which="both", ls="--", linewidth=0.5)
    plt.yscale('log')
    plt.savefig(fr'src\Fig\behave_over_iteration\{folder_save}\wasserstein_d{dim}.png')
    plt.close()

    plt.figure(figsize=(12, 8))
    plt.plot(list_n, rmse_test_gp_full_mean_np, label='GP Full', marker='o', linewidth=2, color='blue')
    plt.fill_between(list_n, rmse_test_gp_full_mean_np - rmse_test_gp_full_std_np, rmse_test_gp_full_mean_np + rmse_test_gp_full_std_np, alpha=0.2, color='blue')
    plt.plot(list_n, rmse_test_gp_mean_np, label='GP', marker='o', linewidth=2, color='violet')
    plt.fill_between(list_n, rmse_test_gp_mean_np - rmse_test_gp_std_np, rmse_test_gp_mean_np + rmse_test_gp_std_np, alpha=0.2, color='violet')
    plt.plot(list_n, rmse_test_rfm_ARD_mean_np, label='RFM ARD', marker='o', linewidth=2, color='green')
    plt.fill_between(list_n, rmse_test_rfm_ARD_mean_np - rmse_test_rfm_ARD_std_np, rmse_test_rfm_ARD_mean_np + rmse_test_rfm_ARD_std_np, alpha=0.2, color='green')
    plt.plot(list_n, rmse_test_rfm_mean_np, label='RFM no ARD', marker='o', linewidth=2, color='red')
    plt.fill_between(list_n, rmse_test_rfm_mean_np - rmse_test_rfm_std_np, rmse_test_rfm_mean_np + rmse_test_rfm_std_np, alpha=0.2, color='red')
    plt.plot(list_n, rmse_test_realK_mean_np, label='Real K', marker='o', linestyle='--', linewidth=2, color='black')
    plt.fill_between(list_n, rmse_test_realK_mean_np - rmse_test_realK_std_np, rmse_test_realK_mean_np + rmse_test_realK_std_np, alpha=0.2, color='black')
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

    # subplot with nlpd and coverage
    plt.figure(figsize=(16, 8))
    plt.subplot(1, 2, 1)
    plt.plot(list_n, nlpd_gp_full_mean_np, label='GP Full', marker='o', linewidth=2, color='blue')
    plt.fill_between(list_n, nlpd_gp_full_mean_np - nlpd_gp_full_std_np, nlpd_gp_full_mean_np + nlpd_gp_full_std_np, alpha=0.2, color='blue')
    plt.plot(list_n, nlpd_gp_mean_np, label='GP', marker='o', linewidth=2, color='violet')
    plt.fill_between(list_n, nlpd_gp_mean_np - nlpd_gp_std_np, nlpd_gp_mean_np + nlpd_gp_std_np, alpha=0.2, color='violet')
    plt.plot(list_n, nlpd_rfm_ARD_mean_np, label='RFM ARD', marker='o', linewidth=2, color='green')
    plt.fill_between(list_n, nlpd_rfm_ARD_mean_np - nlpd_rfm_ARD_std_np, nlpd_rfm_ARD_mean_np + nlpd_rfm_ARD_std_np, alpha=0.2, color='green')
    plt.plot(list_n, nlpd_rfm_mean_np, label='RFM no ARD', marker='o', linewidth=2, color='red')
    plt.fill_between(list_n, nlpd_rfm_mean_np - nlpd_rfm_std_np, nlpd_rfm_mean_np + nlpd_rfm_std_np, alpha=0.2, color='red')
    plt.xlabel('Number of training points n', fontsize=14, fontweight='bold')   
    plt.ylabel('NLPD', fontsize=14, fontweight='bold')
    plt.title(f'NLPD vs Number of Training Points (d={dim})', fontsize=16, fontweight='bold')
    plt.xticks(fontsize=12)
    plt.yticks(fontsize=12)
    plt.legend()
    plt.grid(True, which="both", ls="--", linewidth=0.5)
    plt.yscale('log')
    plt.subplot(1, 2, 2)
    plt.plot(list_n, coverage_gp_full_mean_np, label='GP Full', marker='o', linewidth=2, color='blue')
    plt.fill_between(list_n, coverage_gp_full_mean_np - coverage_gp_full_std_np, coverage_gp_full_mean_np + coverage_gp_full_std_np, alpha=0.2, color='blue')
    plt.plot(list_n, coverage_gp_mean_np, label='GP', marker='o', linewidth=2, color='violet')
    plt.fill_between(list_n, coverage_gp_mean_np - coverage_gp_std_np, coverage_gp_mean_np + coverage_gp_std_np, alpha=0.2, color='violet')
    plt.plot(list_n, coverage_rfm_ARD_mean_np, label='RFM ARD', marker='o', linewidth=2, color='green')
    plt.fill_between(list_n, coverage_rfm_ARD_mean_np - coverage_rfm_ARD_std_np, coverage_rfm_ARD_mean_np + coverage_rfm_ARD_std_np, alpha=0.2, color='green')
    plt.plot(list_n, coverage_rfm_mean_np, label='RFM no ARD', marker='o', linewidth=2, color='red')
    plt.fill_between(list_n, coverage_rfm_mean_np - coverage_rfm_std_np, coverage_rfm_mean_np + coverage_rfm_std_np, alpha=0.2, color='red')
    plt.xlabel('Number of training points n', fontsize=14, fontweight='bold')
    plt.ylabel('Coverage', fontsize=14, fontweight='bold')
    plt.title(f'Coverage vs Number of Training Points (d={dim})', fontsize=16, fontweight='bold')
    plt.xticks(fontsize=12)
    plt.yticks(fontsize=12)
    plt.legend()
    plt.grid(True, which="both", ls="--", linewidth=0.5)
    # plt.yscale('log')
    plt.savefig(fr'src\Fig\behave_over_iteration\{folder_save}\nlpd_coverage_d{dim}.png')
    plt.close()

    plt.figure(figsize=(16, 8))
    plt.subplot(1, 2, 1)
    plt.plot(list_n, delta_logdet_gp_full_mean_np, label='GP Full', marker='o', linewidth=2, color='blue')
    plt.fill_between(list_n, delta_logdet_gp_full_mean_np - delta_logdet_gp_full_std_np, delta_logdet_gp_full_mean_np + delta_logdet_gp_full_std_np, alpha=0.2, color='blue')
    plt.plot(list_n, delta_logdet_gp_mean_np, label='GP', marker='o', linewidth=2, color='violet')
    plt.fill_between(list_n, delta_logdet_gp_mean_np - delta_logdet_gp_std_np, delta_logdet_gp_mean_np + delta_logdet_gp_std_np, alpha=0.2, color='violet')
    plt.plot(list_n, delta_logdet_rfm_ARD_mean_np, label='RFM ARD', marker='o', linewidth=2, color='green')
    plt.fill_between(list_n, delta_logdet_rfm_ARD_mean_np - delta_logdet_rfm_ARD_std_np, delta_logdet_rfm_ARD_mean_np + delta_logdet_rfm_ARD_std_np, alpha=0.2, color='green')
    plt.plot(list_n, delta_logdet_rfm_mean_np, label='RFM no ARD', marker='o', linewidth=2, color='red')
    plt.fill_between(list_n, delta_logdet_rfm_mean_np - delta_logdet_rfm_std_np, delta_logdet_rfm_mean_np + delta_logdet_rfm_std_np, alpha=0.2, color='red')
    plt.xlabel('Number of training points n', fontsize=14, fontweight='bold')
    plt.ylabel('Delta Log-Determinant', fontsize=14, fontweight='bold')
    plt.title(f'Delta Log-Determinant vs Number of Training Points (d={dim})', fontsize=16, fontweight='bold')
    plt.xticks(fontsize=12)
    plt.yticks(fontsize=12)
    plt.legend()
    plt.grid(True, which="both", ls="--", linewidth=0.5)
    # plt.yscale('log')
    plt.subplot(1, 2, 2)
    plt.plot(list_n, trace_ratio_gp_full_mean_np, label='GP Full', marker='o', linewidth=2, color='blue')
    plt.fill_between(list_n, trace_ratio_gp_full_mean_np - trace_ratio_gp_full_std_np, trace_ratio_gp_full_mean_np + trace_ratio_gp_full_std_np, alpha=0.2, color='blue')
    plt.plot(list_n, trace_ratio_gp_mean_np, label='GP', marker='o', linewidth=2, color='violet')
    plt.fill_between(list_n, trace_ratio_gp_mean_np - trace_ratio_gp_std_np, trace_ratio_gp_mean_np + trace_ratio_gp_std_np, alpha=0.2, color='violet')
    plt.plot(list_n, trace_ratio_rfm_ARD_mean_np, label='RFM ARD', marker='o', linewidth=2, color='green')
    plt.fill_between(list_n, trace_ratio_rfm_ARD_mean_np - trace_ratio_rfm_ARD_std_np, trace_ratio_rfm_ARD_mean_np + trace_ratio_rfm_ARD_std_np, alpha=0.2, color='green')
    plt.plot(list_n, trace_ratio_rfm_mean_np, label='RFM no ARD', marker='o', linewidth=2, color='red')
    plt.fill_between(list_n, trace_ratio_rfm_mean_np - trace_ratio_rfm_std_np, trace_ratio_rfm_mean_np + trace_ratio_rfm_std_np, alpha=0.2, color='red')
    plt.xlabel('Number of training points n', fontsize=14, fontweight='bold')       
    plt.ylabel('Trace Ratio', fontsize=14, fontweight='bold')
    plt.title(f'Trace Ratio vs Number of Training Points (d={dim})', fontsize=16, fontweight='bold')
    plt.xticks(fontsize=12)
    plt.yticks(fontsize=12)
    plt.legend()
    plt.grid(True, which="both", ls="--", linewidth=0.5)
    plt.yscale('log')
    plt.savefig(fr'src\Fig\behave_over_iteration\{folder_save}\logdet_trace_d{dim}.png')
    plt.close()
