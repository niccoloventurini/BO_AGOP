from utils import RFM
import numpy as np
import torch


# test_n = 100
# dim = 25
# def f_cubic(X):
#     # this function is, f(x) = 5 * x1^3 + 2 * x11^2 + 10 * x21
#     if X.shape[1] < 3:
#         raise ValueError("d must be at least 3")
    
#     return (5 * X[:, 0]**3 + 2 * X[:, 10]**2 + 10 * X[:, 20])[:, None]   

# np.random.seed(0)
# torch.manual_seed(0)
# X_full = np.random.normal(size=(test_n, dim))
# X_test = np.random.normal(size=(test_n, dim))

# # divide the dataset by the sqrt of the dimension to keep the variance constant
# X_full = X_full / np.sqrt(dim)
# X_test = X_test / np.sqrt(dim)

# y_full = f_cubic(X_full)
# y_test = f_cubic(X_test)

# T=10

# model_rfm = RFM(X_train=X_full, y_train=y_full.flatten(), T=T, gamma=1.0, eps=1e-12, lam=1e-3, K_true=None, norm_control=False, baseline=False, ARD=True
#             )

# model_rfm.fit()
# # print(model_rfm.M_rfm)
# print(model_rfm.rmse(X_test, y_test.flatten()))

# # without ARD
# model_rfm_no_ARD = RFM(X_train=X_full, y_train=y_full.flatten(), T=T, gamma=1.0, eps=1e-12, lam=1e-3, K_true=None, norm_control=False, baseline=False, ARD=False
#             )
# model_rfm_no_ARD.fit()
# print(model_rfm_no_ARD.rmse(X_test, y_test.flatten()))

from utils import train_and_plot_gen_ARD
import numpy as np

N = 2000

list_n = np.concatenate(
        (np.arange(20, int(0.1 * N), 20), np.arange(int(0.1 * N), N + 1, 450))
    )

test_n = 500
T = 10  # number of RFM iterations
T_gp = 1000  # number of GP training iterations
norm_control = False
dim = 100

# train RFM and GP on synthetic data 
# train_and_plot_synthetic(list_n=list_n, test_n=test_n, T=T, T_gp=T_gp, norm_control=norm_control, dim=dim)

desc = ["cubic", "fstar", "randmat"]

# train RFM and GP on generated data with different functions
desc_loaded_error_data = ["RFM Baseline", "RFM", "GP Diag Metric", "GP Full Metric"]
train_and_plot_gen_ARD(list_n=list_n, desc=desc, test_n=test_n, T=T, T_gp=T_gp, norm_control=norm_control, dim=dim, load_error_data_path="src/Fig/curse_of_dimensionality/d_100/RFM_ARD/RMSE", desc_loaded_error_data=desc_loaded_error_data)