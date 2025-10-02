import numpy as np
from scipy.spatial.distance import cdist
from utils import rfm, K_mah, create_synth_joint, train_gp
import torch
import matplotlib.pyplot as plt

data_n = 10
# gamma_gen = 1
gamma_gen = 0.1
full_metric = True
test_n = 10

# Generate datasets for different d and rotation settings, each with its own variable
X_train_1_rot, y_train_1_rot, X_test_1_rot, y_test_1_rot, M_true_1_rot = create_synth_joint(
    n=data_n, d=1, m_test=test_n, gamma=gamma_gen, var=1.0, rotate=True, seed=0
)
X_train_1_align, y_train_1_align, X_test_1_align, y_test_1_align, M_true_1_align = create_synth_joint(
    n=data_n, d=1, m_test=test_n, gamma=gamma_gen, var=1.0, rotate=False, seed=0
)
X_train_2_rot, y_train_2_rot, X_test_2_rot, y_test_2_rot, M_true_2_rot = create_synth_joint(
    n=data_n, d=2, m_test=test_n, gamma=gamma_gen, var=1.0, rotate=True, seed=0
)
X_train_2_align, y_train_2_align, X_test_2_align, y_test_2_align, M_true_2_align = create_synth_joint(
    n=data_n, d=2, m_test=test_n, gamma=gamma_gen, var=1.0, rotate=False, seed=0
)
X_train_3_rot, y_train_3_rot, X_test_3_rot, y_test_3_rot, M_true_3_rot = create_synth_joint(
    n=data_n, d=3, m_test=test_n, gamma=gamma_gen, var=1.0, rotate=True, seed=0
)
X_train_3_align, y_train_3_align, X_test_3_align, y_test_3_align, M_true_3_align = create_synth_joint(
    n=data_n, d=3, m_test=test_n, gamma=gamma_gen, var=1.0, rotate=False, seed=0
)
X_train_5_rot, y_train_5_rot, X_test_5_rot, y_test_5_rot, M_true_5_rot = create_synth_joint(
    n=data_n, d=5, m_test=test_n, gamma=gamma_gen, var=1.0, rotate=True, seed=0
)
X_train_5_align, y_train_5_align, X_test_5_align, y_test_5_align, M_true_5_align = create_synth_joint(
    n=data_n, d=5, m_test=test_n, gamma=gamma_gen, var=1.0, rotate=False, seed=0
)
X_train_100_rot, y_train_100_rot, X_test_100_rot, y_test_100_rot, M_true_100_rot = create_synth_joint(
    n=data_n, d=100, m_test=test_n, gamma=gamma_gen, var=1.0, rotate=True, seed=0
)
X_train_100_align, y_train_100_align, X_test_100_align, y_test_100_align, M_true_100_align = create_synth_joint(
    n=data_n, d=100, m_test=test_n, gamma=gamma_gen, var=1.0, rotate=False, seed=0
)
# X_train_2000_rot, y_train_2000_rot, X_test_2000_rot, y_test_2000_rot, M_true_2000_rot = create_synth_joint(
#     n=data_n, d=2000, m_test=test_n, gamma=gamma_gen, var=1.0, rotate=True, seed=0
# )
# X_train_10_align, y_train_10_align, X_test_10_align, y_test_10_align, M_true_10_align = create_synth_joint(
    # n=data_n, d=10, m_test=test_n, gamma=gamma_gen, var=1.0, rotate=False, seed=0
# )

T = 10
gamma = 1.0
eps = 1e-6
lam = 1e-3

datasets = [
    # (X_train, y_train, X_test, y_test, description)
    (X_train_1_rot, y_train_1_rot, X_test_1_rot, y_test_1_rot, M_true_1_rot, "1D rotate"),
    (X_train_1_align, y_train_1_align, X_test_1_align, y_test_1_align, M_true_1_align, "1D align"),
    (X_train_2_rot, y_train_2_rot, X_test_2_rot, y_test_2_rot, M_true_2_rot, "2D rotate"),
    (X_train_2_align, y_train_2_align, X_test_2_align, y_test_2_align, M_true_2_align, "2D align"),
    (X_train_3_rot, y_train_3_rot, X_test_3_rot, y_test_3_rot, M_true_3_rot, "3D rotate"),
    (X_train_3_align, y_train_3_align, X_test_3_align, y_test_3_align, M_true_3_align, "3D align"),
    (X_train_5_rot, y_train_5_rot, X_test_5_rot, y_test_5_rot, M_true_5_rot, "5D rotate"),
    (X_train_5_align, y_train_5_align, X_test_5_align, y_test_5_align, M_true_5_align, "5D align"),
    # (X_train_100_rot, y_train_100_rot, X_test_100_rot, y_test_100_rot, M_true_100_rot, "100D rotate"),
    # (X_train_100_align, y_train_100_align, X_test_100_align, y_test_100_align, M_true_100_align, "100D align"),
    # (X_train_2000_rot, y_train_2000_rot, X_test_2000_rot, y_test_2000_rot, M_true_2000_rot, "2000D rotate"),
    # (X_train_10_align, y_train_10_align, X_test_10_align, y_test_10_align, M_true_10_align, "10D align"),
]

results = []

for X_train, y_train, X_test, y_test, M_true, desc in datasets:
    K_train = K_mah(X1=X_train, X2=X_train, M=M_true, gamma=gamma, var=1.0)
    M_rfm, alpha_rfm, list_align, list_rmse, list_rmse_test = rfm(
        T, X_train, y_train, K_train, gamma=gamma, eps=eps, lam=lam, X_test=X_test, y_test=y_test
    )

    _, _ , K_gp, list_allignment_gp, list_rmse_train_gp, list_rmse_test_gp, _, _ = train_gp(
        T, torch.tensor(X_train, dtype=torch.float32), torch.tensor(y_train, dtype=torch.float32), 
        X_test=torch.tensor(X_test, dtype=torch.float32), y_test=torch.tensor(y_test, dtype=torch.float32), 
        full_metric=full_metric, K_true=K_train)
    
    results.append({
        "desc": desc,
        "train_rmse_rfm": list_rmse,
        "test_rmse_rfm": list_rmse_test,
        "alignment_rfm": list_align,
        "train_rmse_gp": list_rmse_train_gp,
        "test_rmse_gp": list_rmse_test_gp,
        "alignment_gp": list_allignment_gp,
        # "final_test_rmse": rmse_rfm_test
    })


for i in range(len(datasets)//2):
    desc = results[i*2]["desc"]
    plt.figure(figsize=(20,6))
    
    plt.subplot(1,2,1)
    plt.plot(results[i*2]["alignment_rfm"], label="RFM Rot", linestyle='-', marker='o')
    plt.plot(results[i*2]["alignment_gp"], label="GP Rot", linestyle='-', marker='x')
    plt.plot(results[i*2+1]["alignment_rfm"], label="RFM Align", linestyle='--', marker='o')
    plt.plot(results[i*2+1]["alignment_gp"], label="GP Align", linestyle='--', marker='x')
    plt.xlabel("Iteration")
    plt.ylabel("Kernel Alignment")
    plt.title(f"Kernel Alignment over Iterations - {desc*2}-align")
    plt.legend()
    
    plt.subplot(1,2,2)
    plt.plot(results[i*2]["train_rmse_rfm"], label="RFM Train RMSE (rot)", linestyle='-', marker='o')
    plt.plot(results[i*2]["test_rmse_rfm"], label="RFM Test RMSE (rot)", linestyle='-', marker='o') 
    plt.plot(results[i*2]["train_rmse_gp"], label="GP Train RMSE (rot)", linestyle='-', marker='x')
    plt.plot(results[i*2]["test_rmse_gp"], label="GP Test RMSE (rot)", linestyle='-', marker='x')
    plt.plot(results[i*2+1]["train_rmse_rfm"], label="RFM Train RMSE (align)", linestyle='--', marker='o')
    plt.plot(results[i*2+1]["test_rmse_rfm"], label="RFM Test RMSE (align)", linestyle='--', marker='o') 
    plt.plot(results[i*2+1]["train_rmse_gp"], label="GP Train RMSE (align)", linestyle='--', marker='x')
    plt.plot(results[i*2+1]["test_rmse_gp"], label="GP Test RMSE (align)", linestyle='--', marker='x')
    plt.xlabel("Iteration")
    plt.ylabel("RMSE")
    plt.title(f"RMSE over Iterations - {desc*2}-align")
    plt.ylim(bottom=-0.005, top=1)
    plt.legend()
    
    plt.tight_layout()
    # plt.show()
    if full_metric:
        plt.savefig(f'src/Fig/compare_GP_RFM_new_grad/full_metric/{desc}_n_{data_n}_gamma_{gamma_gen}.png')
    else:   
        plt.savefig(f'src/Fig/compare_GP_RFM_new_grad/{desc}_n_{data_n}_gamma_{gamma_gen}.png')
    plt.clf()



