import gpytorch
from utils import K_mah, RFM, train_gp
import numpy as np
import matplotlib.pyplot as plt
import torch

# define target function
def fstar(X):
    # this function is, f(x) = x1 * x2 * 1_{x5 > 0}
    return (X[:, 0] * X[:, 1] * (X[:, 4] > 0))[:,None]

# set the random seed for reproducibility
np.random.seed(0)
torch.manual_seed(0)

# create low rank data
n = 1000
# d = 20
d_list = [5,10,20,50,100]
n_test = 1000   
n_val = 500
T=5

full_metric = True
norm_control = False

list_rmse_test = []
list_rmse_test_gp = []

for d in d_list:
    print(f"Running for d = {d}")
    X_train = np.random.normal(scale=0.5, size=(n,d))
    X_test = np.random.normal(scale=0.5, size=(n_test,d))
    X_val = np.random.normal(scale=0.5, size=(n_val,d))

    y_train = fstar(X_train)
    y_test = fstar(X_test)
    y_val = fstar(X_val)

    print(X_train.shape, X_test.shape, y_train.shape, y_test.shape)

    model_rfm = RFM(X_train=X_train, y_train=y_train.flatten(), T=T, gamma=1.0, eps=1e-12, lam=1e-3, K_true=None, norm_control=norm_control)

    model_rfm.fit(X_val, y_val.flatten())
    list_rmse = model_rfm.list_rmse
    list_rmse_test.append(model_rfm.rmse(X_test, y_test.flatten()))

    # plt.imshow(model_rfm.M_rfm, cmap='bwr')
    # plt.colorbar()
    # plt.title("Learned Metric M via RFM")
    # # plt.show()
    # plt.savefig(f"src/Fig/fstar/M_RFM_{d}d.png")

    model_gp, _, _, _, list_rmse_train_gp, list_rmse_val_gp, _, best_M_gp = train_gp(
        T=5,
        X_train=torch.tensor(X_train, dtype=torch.float32),
        y_train=torch.tensor(y_train, dtype=torch.float32),
        X_test=torch.tensor(X_test, dtype=torch.float32),
        y_test=torch.tensor(y_test, dtype=torch.float32),
        full_metric=full_metric,
        K_true=None
    )

    print("GP learned metric M:")
    print(best_M_gp)

    model_gp.eval()
    likelihood = model_gp.likelihood
    with torch.no_grad():
        pred_test = likelihood(model_gp(torch.tensor(X_test, dtype=torch.float32)))
        mean_test = pred_test.mean
        rmse_gp = torch.sqrt(torch.mean((torch.tensor(y_test, dtype=torch.float32) - mean_test)**2)).item()
        print(f"GP Test RMSE: {rmse_gp}")
        list_rmse_test_gp.append(rmse_gp)

    # plt.imshow(best_M_gp)
    # plt.colorbar()
    # plt.title("Learned Metric M via GP")
    # # plt.show()
    # if full_metric:
    #     plt.savefig(f"src/Fig/fstar/M_GP_fullmetric_{d}d.png")
    # else:
    #     plt.savefig(f"src/Fig/fstar/M_GP_{d}d.png")
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.imshow(best_M_gp, cmap='bwr')
    plt.colorbar()
    plt.title(f"GP Learned Metric M (d={d})")
    plt.tight_layout()
    plt.subplot(1, 2, 2)
    plt.imshow(model_rfm.M_rfm, cmap='bwr')
    plt.colorbar()
    plt.title(f"RFM Learned Metric M (d={d})")
    plt.suptitle(f"Results (d={d})")
    plt.tight_layout()
    if not norm_control and full_metric:
        plt.savefig(f"src/Fig/fstar/heatmap_fm_{d}.png")
    elif not norm_control and not full_metric:
        plt.savefig(f"src/Fig/fstar/heatmap_{d}.png")
    elif norm_control and full_metric:
        plt.savefig(f"src/Fig/fstar/heatmap_fm_nc_{d}.png")
    elif norm_control and not full_metric:
        plt.savefig(f"src/Fig/fstar/heatmap_nc_{d}.png")


# plot training and test RMSE
plt.figure(figsize=(12, 5))
plt.plot(d_list, list_rmse_test_gp, label="Test RMSE GP", marker='x', color='b')
plt.plot(d_list, list_rmse_test, label="Test RMSE RFM", marker='o', color='r')
plt.xlabel("d")
plt.ylabel("RMSE")
plt.title("RMSE over d")
plt.grid()
plt.legend()
if full_metric and not norm_control:
    plt.savefig(f"src/Fig/fstar/RMSE_fm_{d}d.png")
elif not full_metric and not norm_control:
    plt.savefig(f"src/Fig/fstar/RMSE_{d}d.png")
elif full_metric and norm_control:
    plt.savefig(f"src/Fig/fstar/RMSE_fm_nc_{d}d.png")
else:
    plt.savefig(f"src/Fig/fstar/RMSE_nc_{d}d.png")






 # plot training and test RMSE
    # plt.plot(list_rmse, label="Train RMSE", marker='*', color='b')
    # plt.plot(list_rmse_test, label="Test RMSE", marker='o', color='r')
    # plt.xlabel("Iteration")
    # plt.ylabel("RMSE")
    # plt.title("RMSE over Iterations")
    # plt.legend()
    # plt.show()
    # plt.savefig(f"src/Fig/fstar/RMSE_RFM_{d}d.png")

    # do the same with GP