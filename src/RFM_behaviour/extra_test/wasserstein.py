from utils import  create_synth_joint, K_mah, RFM, train_gp, compute_bures_wasserstein
import numpy as np
import matplotlib.pyplot as plt
import torch

list_dim = [2,3,4,5,7,10]

list_seed = [0, 1, 2, 3, 4]
T_gp = 500

list_n = [10,20,30,40,50,75,100,125,150,200,250]
test_n = 50



for dim in list_dim:

    list_bures_distance_gp_full = []
    list_mean_distance_gp_full = []
    list_wasserstein_distance_gp_full = []
    list_rmse_test_gp_full = []

    list_bures_distance_gp = []
    list_mean_distance_gp = []
    list_wasserstein_distance_gp = []
    list_rmse_test_gp = []

    list_bures_distance_rfm_ARD = []
    list_mean_distance_rfm_ARD = []
    list_wasserstein_distance_rfm_ARD = []
    list_rmse_test_rfm_ARD = []

    list_bures_distance_rfm = []
    list_mean_distance_rfm = []
    list_wasserstein_distance_rfm = []
    list_rmse_test_rfm = []
    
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

            rfm_model_ARD.fit(X_val=X_test_rot, y_val=y_test_rot.flatten())

            rfm_model = RFM(
                            X_train=X_train, y_train=y_train.flatten(), T=3, norm_control=False, gamma=1.0, eps=1e-3, lam=1e-3, K_true=None, baseline=False, ARD=False, alignf=False, y_train_full=None, each_iter=False, M_true=M_true_rot
                        )

            rfm_model.fit(X_val=X_test_rot, y_val=y_test_rot.flatten())

            list_rmse_test_rfm_ARD.append(rfm_model_ARD.rmse(X_test_rot, y_test_rot.flatten()))
            list_rmse_test_rfm.append(rfm_model.rmse(X_test_rot, y_test_rot.flatten()))

            model_gp_rot_full, likelihood_rot_full, K_gp_rot_full, _, M_gp_rot_full, gamma_gp_rot_full, _, rmse_test_rot_full, _, _, _ = train_gp(
                    T=T_gp, X_train=torch.tensor(X_train, dtype=torch.float64), y_train=torch.tensor(y_train, dtype=torch.float64), X_test=torch.tensor(X_test_rot, dtype=torch.float64), y_test=torch.tensor(y_test_rot.flatten(), dtype=torch.float64), full_metric=True,K_true=None, M_true=None
                )

            model_gp_rot, likelihood_rot, K_gp_rot, _, M_gp_rot, gamma_gp_rot, _, rmse_test_rot, _, _, _ = train_gp(
                    T=T_gp, X_train=torch.tensor(X_train, dtype=torch.float64), y_train=torch.tensor(y_train, dtype=torch.float64), X_test=torch.tensor(X_test_rot, dtype=torch.float64), y_test=torch.tensor(y_test_rot.flatten(), dtype=torch.float64), full_metric=False,K_true=None, M_true=None
                )
            
            list_rmse_test_gp_full.append(rmse_test_rot_full[-1])
            list_rmse_test_gp.append(rmse_test_rot[-1])

            bures_gp_full, wasserstein_gp_full, mean_term_gp_full = compute_bures_wasserstein(
                X_train=X_train,
                X_test=X_test_rot,
                M_true=M_true_rot,
                gamma_true=1.0,
                M_mod=M_gp_rot_full,
                gamma_mod=gamma_gp_rot_full,
                ftr=y_train.flatten()
            )
            
            bures_gp, wasserstein_gp, mean_term_gp = compute_bures_wasserstein(
                X_train=X_train,
                X_test=X_test_rot,
                M_true=M_true_rot,
                gamma_true=1.0,
                M_mod=M_gp_rot,
                gamma_mod=gamma_gp_rot,
                ftr=y_train.flatten()
            )
            
            bures_rfm_ard, wasserstein_rfm_ard, mean_term_rfm_ard =  compute_bures_wasserstein(
                X_train=X_train,
                X_test=X_test_rot,
                M_true=M_true_rot,
                gamma_true=1.0,
                M_mod=rfm_model_ARD.M_rfm,
                gamma_mod=rfm_model_ARD.gamma,
                ftr=y_train.flatten()
            )

            bures_rfm, wasserstein_rfm, mean_term_rfm = compute_bures_wasserstein(
                X_train=X_train,
                X_test=X_test_rot,
                M_true=M_true_rot,
                gamma_true=1.0,
                M_mod=rfm_model.M_rfm,
                gamma_mod=rfm_model.gamma,
                ftr=y_train.flatten()
            )


            list_bures_distance_gp_full.append(bures_gp_full); list_mean_distance_gp_full.append(mean_term_gp_full); list_wasserstein_distance_gp_full.append(wasserstein_gp_full)
            list_bures_distance_gp.append(bures_gp); list_mean_distance_gp.append(mean_term_gp); list_wasserstein_distance_gp.append(wasserstein_gp)
            list_bures_distance_rfm_ARD.append(bures_rfm_ard); list_mean_distance_rfm_ARD.append(mean_term_rfm_ard); list_wasserstein_distance_rfm_ARD.append(wasserstein_rfm_ard)
            list_bures_distance_rfm.append(bures_rfm); list_mean_distance_rfm.append(mean_term_rfm); list_wasserstein_distance_rfm.append(wasserstein_rfm)

    # save the data for plotting later
    np.savez(fr'src\RFM_behaviour\Data\wasserstein\wasserstein_metric_data_d{dim}.npz',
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
    plt.ylabel('Bures Metric', fontweight='bold', fontsize=14)
    plt.title(f'Bures Metric vs Number of Training Points (d={dim})', fontweight='bold', fontsize=16)
    plt.xticks(fontsize=12)
    plt.yticks(fontsize=12)
    plt.legend()
    plt.grid()
    plt.savefig(fr'src\Fig\behave_over_iteration\wasserstein\bures_d{dim}.png')
    plt.close()


    plt.figure(figsize=(12, 8))
    plt.plot(list_n, mean_gp_full_mean_np, label='GP Full', marker='o', linewidth=2, color='blue')
    plt.fill_between(list_n, mean_gp_full_mean_np - mean_gp_full_std_np, mean_gp_full_mean_np + mean_gp_full_std_np, alpha=0.2, color='blue')
    plt.plot(list_n, mean_gp_mean_np, label='GP', marker='o', linewidth=2, color='purple')
    plt.fill_between(list_n, mean_gp_mean_np - mean_gp_std_np, mean_gp_mean_np + mean_gp_std_np, alpha=0.2, color='purple')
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
    plt.grid()
    plt.savefig(fr'src\Fig\behave_over_iteration\wasserstein\mean_term_d{dim}.png')
    plt.close() 

    plt.figure(figsize=(12, 8))
    plt.plot(list_n, wasserstein_gp_full_mean_np, label='GP Full', marker='o', linewidth=2, color='blue')
    plt.fill_between(list_n, wasserstein_gp_full_mean_np - wasserstein_gp_full_std_np, wasserstein_gp_full_mean_np + wasserstein_gp_full_std_np, alpha=0.2, color='blue')
    plt.plot(list_n, wasserstein_gp_mean_np, label='GP', marker='o', linewidth=2, color='purple')
    plt.fill_between(list_n, wasserstein_gp_mean_np - wasserstein_gp_std_np, wasserstein_gp_mean_np + wasserstein_gp_std_np, alpha=0.2, color='purple')
    plt.plot(list_n, wasserstein_rfm_ARD_mean_np, label='RFM ARD', marker='o', linewidth=2, color='green')
    plt.fill_between(list_n, wasserstein_rfm_ARD_mean_np - wasserstein_rfm_ARD_std_np, wasserstein_rfm_ARD_mean_np + wasserstein_rfm_ARD_std_np, alpha=0.2, color='green')
    plt.plot(list_n, wasserstein_rfm_mean_np, label='RFM no ARD', marker='o', linewidth=2, color='red')
    plt.fill_between(list_n, wasserstein_rfm_mean_np - wasserstein_rfm_std_np, wasserstein_rfm_mean_np + wasserstein_rfm_std_np, alpha=0.2, color='red')
    plt.xlabel('Number of training points n', fontsize=14, fontweight='bold')
    plt.ylabel('Mean Term', fontsize=14, fontweight='bold')
    plt.title(f'Mean Term vs Number of Training Points (d={dim})', fontsize=16, fontweight='bold')
    plt.xticks(fontsize=12)
    plt.yticks(fontsize=12)
    plt.legend()
    plt.grid()
    plt.savefig(fr'src\Fig\behave_over_iteration\wasserstein\wasserstein_d{dim}.png')
    plt.close()

    plt.figure(figsize=(12, 8))
    plt.plot(list_n, rmse_test_gp_full_mean_np, label='GP Full', marker='o', linewidth=2, color='blue')
    plt.fill_between(list_n, rmse_test_gp_full_mean_np - rmse_test_gp_full_std_np, rmse_test_gp_full_mean_np + rmse_test_gp_full_std_np, alpha=0.2, color='blue')
    plt.plot(list_n, rmse_test_gp_mean_np, label='GP', marker='o', linewidth=2, color='purple')
    plt.fill_between(list_n, rmse_test_gp_mean_np - rmse_test_gp_std_np, rmse_test_gp_mean_np + rmse_test_gp_std_np, alpha=0.2, color='purple')
    plt.plot(list_n, rmse_test_rfm_ARD_mean_np, label='RFM ARD', marker='o', linewidth=2, color='green')
    plt.fill_between(list_n, rmse_test_rfm_ARD_mean_np - rmse_test_rfm_ARD_std_np, rmse_test_rfm_ARD_mean_np + rmse_test_rfm_ARD_std_np, alpha=0.2, color='green')
    plt.plot(list_n, rmse_test_rfm_mean_np, label='RFM no ARD', marker='o', linewidth=2, color='red')
    plt.fill_between(list_n, rmse_test_rfm_mean_np - rmse_test_rfm_std_np, rmse_test_rfm_mean_np + rmse_test_rfm_std_np, alpha=0.2, color='red')
    plt.xlabel('Number of training points n', fontsize=14, fontweight='bold')
    plt.ylabel('RMSE', fontsize=14, fontweight='bold')
    plt.title(f'RMSE vs Number of Training Points (d={dim})', fontsize=16, fontweight='bold')
    plt.xticks(fontsize=12)
    plt.yticks(fontsize=12)
    plt.yscale('log')
    plt.legend()
    plt.grid()
    plt.savefig(fr'src\Fig\behave_over_iteration\wasserstein\rmse_d{dim}.png')
    plt.close()