import torch
import numpy as np
import matplotlib.pyplot as plt
from utils import RFM, train_gp, kernel_alignment, K_mah

# device = "cuda" if torch.cuda.is_available() else "cpu"
device = "cpu"

# generate synthetic data
n = 1000
d = 200
T = 10
norm_control = False

# set the seed
np.random.seed(0)
torch.manual_seed(0)


X_full = np.random.normal(size=(n, d))
X_full = torch.tensor(X_full, dtype=torch.float32, device=device)

true_K = torch.randn((10, 10), requires_grad=False, device=device)
randmat = lambda X: torch.matmul(X[:, :10], true_K[: X.shape[1], :]).reshape(-1, 1)
d_test_list = [10,20,50,100,150,175,200]

list_rmse_test_gp = []
list_rmse_test_rfm = []

for dim in d_test_list:
    print(f"Running for d = {dim}")
    X_tmp = X_full[:, :dim] / np.sqrt(dim)  # scale to keep variance 1
    y = randmat(X_tmp)
    # make y a numpy array
    y = y.cpu().numpy()
    X_tmp = X_tmp.cpu().numpy()

    # split into train and test
    rng = np.random.default_rng()
    perm = rng.permutation(n)
    n_train = int(0.7 * n)
    n_val = int(0.1 * n)
    # remaining for test to ensure sum equals n
    n_test = n - n_train - n_val

    idx_train = perm[:n_train]
    idx_val = perm[n_train:n_train + n_val]
    idx_test = perm[n_train + n_val:]

    X_train, y_train = X_tmp[idx_train], y[idx_train].flatten()
    X_val, y_val = X_tmp[idx_val], y[idx_val].flatten()
    X_test, y_test = X_tmp[idx_test], y[idx_test].flatten()

    print("Training RFM...")
    model_rfm = RFM(X_train=X_train, y_train=y_train, T=T, gamma=1.0, eps=1e-12, lam=1e-3, K_true=None, norm_control=norm_control)
    model_rfm.fit(X_val, y_val)

    # predict on test set
    list_rmse_test_rfm.append(model_rfm.rmse(X_test, y_test))


    print("Training GP...")
    model_gp, _, _, _, list_rmse_train_gp, list_rmse_val_gp, _, best_M_gp = train_gp(
        T=T,
        X_train=torch.tensor(X_train, dtype=torch.float32),
        y_train=torch.tensor(y_train, dtype=torch.float32),
        X_test=torch.tensor(X_val, dtype=torch.float32),
        y_test=torch.tensor(y_val, dtype=torch.float32),
        full_metric=True,
        K_true=None
    )
    
    print("GP learned metric M:")
    print(best_M_gp)
    
    # make the predictions on the test set
    model_gp.eval()
    likelihood = model_gp.likelihood
    with torch.no_grad():
        pred_test = likelihood(model_gp(torch.tensor(X_test, dtype=torch.float32)))
        mean_test = pred_test.mean
        rmse_test = torch.sqrt(torch.mean((torch.tensor(y_test, dtype=torch.float32) - mean_test)**2))
        list_rmse_test_gp.append(rmse_test.item())

    # plot and save the RMSE curves next to M heatmaps (one for RFM, one for GP)
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.imshow(best_M_gp, cmap='bwr')
    plt.colorbar()
    plt.title(f"GP Learned Metric M (d={dim})")
    plt.tight_layout()
    plt.subplot(1, 2, 2)
    plt.imshow(model_rfm.M_rfm, cmap='bwr')
    plt.colorbar()
    plt.title(f"RFM Learned Metric M (d={dim})")
    plt.suptitle(f"Results (d={dim})")
    plt.tight_layout()
    if true_K.shape[0] == 10 and true_K.shape[1] == 10:
        if not norm_control:
            plt.savefig(f"src/Fig/randmat/k_true_10_10/1000_heatmap_{dim}.png")
        else:
            plt.savefig(f"src/Fig/randmat/k_true_10_10/1000_heatmap_{dim}_nc.png")
    else:
        if not norm_control:
            plt.savefig(f"src/Fig/randmat/n_{n}_d_{d}/heatmap_{dim}.png")
        else:
            plt.savefig(f"src/Fig/randmat/n_{n}_d_{d}/heatmap_nc_{dim}.png")

plt.figure(figsize=(12, 5))
# plt.subplot(1, 2, 1)
plt.plot(d_test_list, list_rmse_test_gp, label="Test RMSE GP", marker='x', color='b')
plt.plot(d_test_list, list_rmse_test_rfm, label="Test RMSE RFM", marker='o', color='r')
plt.grid()
plt.title(f"RMSE over d")
plt.xlabel("d")
plt.ylabel("RMSE")
plt.legend()
plt.tight_layout()
if true_K.shape[0] == 10 and true_K.shape[1] == 10:
    if not norm_control:
        plt.savefig(f"src/Fig/randmat/k_true_10_10/1000_rmse_all.png")
    else:
        plt.savefig(f"src/Fig/randmat/k_true_10_10/1000_rmse_all_nc.png")
else:
    if not norm_control:
        plt.savefig(f"src/Fig/randmat/n_{n}_d_{d}/rmse_all.png")
    else:
        plt.savefig(f"src/Fig/randmat/n_{n}_d_{d}/rmse_all_nc.png")

