import numpy as np
from scipy.spatial.distance import cdist
from utils import rfm, K_mah, create_synth_joint
import matplotlib.pyplot as plt

data_n = 500
# gamma_gen = 1
gamma_gen = 0.33
test_n = 500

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


T = 35
gamma = 1.0
eps = 1e-6
lam = 1e-3

# List of all dataset variants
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
]

results = []

for X_train, y_train, X_test, y_test, M_true, desc in datasets:
    # K_train = K_mah(X1=X_train, X2=X_train, M=np.eye(X_train.shape[1]), gamma=gamma, var=1.0)
    K_true = K_mah(X1=X_train, X2=X_train, M=M_true, gamma=gamma, var=1.0)
    M_rfm, alpha_rfm, list_align, list_rmse, list_rmse_test = rfm(
        T, X_train, y_train, K_true=K_true, gamma=gamma, eps=eps, lam=lam, X_test=X_test, y_test=y_test
    )
    # K_tetr_rfm = K_mah(X_test, X_train, M_rfm, gamma=gamma, var=1.0)
    # y_rfm_test = alpha_rfm @ K_tetr_rfm.T
    # rmse_rfm_test = np.sqrt(np.mean((y_test - y_rfm_test) ** 2))
    # print(f"Test RMSE RFM {desc}:", rmse_rfm_test)
    results.append({
        "desc": desc,
        "train_rmse": list_rmse,
        "test_rmse": list_rmse_test,
        "alignment": list_align
        # "final_test_rmse": rmse_rfm_test
    })

# Example: plot for one dataset (e.g., 2D rotate=True)
plt.figure(figsize=(10, 8))
for i in range(4):
    plt.plot(results[i*2]["train_rmse"], label=f'Train RMSE {results[i*2]["desc"]}', linestyle='-', marker='o')
    plt.plot(results[i*2]["test_rmse"], label=f'Test RMSE {results[i*2]["desc"]}', linestyle='--', marker='x')
    plt.plot(results[i*2 + 1]["train_rmse"], label=f'Train RMSE {results[i*2 + 1]["desc"]}', linestyle='-', marker='o')
    plt.plot(results[i*2 + 1]["test_rmse"], label=f'Test RMSE {results[i*2 + 1]["desc"]}', linestyle='--', marker='x')
    plt.xlabel('Iteration')
    plt.ylabel('RMSE')
    plt.title(f'Train vs Test RMSE over Iterations ({results[i*2]["desc"]} - align)')
    plt.legend()
    plt.grid()
    plt.tight_layout()
    plt.ylim(-0.1, 1.4)
    # plt.show()
    plt.savefig(f'src/Fig/RMSE/RFM/train-test/RFM_train_test_RMSE_{results[i*2]["desc"]}_n_{data_n}_gamma_{gamma_gen}.png')
    plt.clf()

# plot also the alignment, in a plot insert all the 4 dimensions (rotate and align)
plt.figure(figsize=(10, 8))
for i in range(len(datasets)):
    if i % 2 != 0:
        plt.plot(results[i]["alignment"], label=f'{results[i]["desc"]}', linestyle='-', marker='x')
    else:
        plt.plot(results[i]["alignment"], label=f'{results[i]["desc"]}', linestyle='-', marker='o')
plt.xlabel('Iteration')
plt.ylabel('Alignment')
plt.title(f'Alignment over Iterations (n={data_n}, gamma={gamma_gen})')
plt.legend()
plt.grid()
plt.tight_layout()
plt.ylim(0.6, 1.0)
    # plt.show()
plt.savefig(f'src/Fig/Kernel alignment/RFM/RFM_alignment_n_{data_n}_gamma_{gamma_gen}.png')
    

"""
# Now compute the K_tetr_rfm using the learned M_rfm_2_align
K_tetr_rfm = K_mah(X_test, X_train, M_rfm_2_align, gamma=gamma, var=1.0)
y_rfm_test = alpha_rfm_2_align @ K_tetr_rfm.T

rmse_rfm_test = np.sqrt(np.mean((y_test - y_rfm_test)**2))
print("Test RMSE RFM 2D align:", rmse_rfm_test)

# plot train vs test RMSE
import matplotlib.pyplot as plt
plt.plot(list_rmse_2d_align, label='Train RMSE', linestyle='-', marker='o')
plt.plot(list_rmse_test_2d_align, label='Test RMSE', linestyle='--', marker='x')
plt.xlabel('Iteration')
plt.ylabel('RMSE')
plt.title('Train vs Test RMSE over Iterations')
plt.legend()
plt.grid()
plt.tight_layout()
plt.show()
"""