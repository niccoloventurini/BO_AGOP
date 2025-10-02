from gpytorch.kernels import Kernel
from gpytorch.constraints import Positive
import torch, gpytorch
from utils import kernel_alignment, create_synth_joint, K_mah, MahalanobisLaplaceKernel, ExactGPModel
import numpy as np
import matplotlib.pyplot as plt

data_n = 100
test_n = 80
# gamma_gen = 0.33
gamma_gen = 1.0
T = 100  # iterations

X_train_1_true, y_train_1_true, X_test_1_true, y_test_1_true, M_true_1_true = create_synth_joint(
    n=data_n, d=1, m_test=test_n, gamma=gamma_gen, var=1.0, rotate=True, seed=0
)
X_train_1_false, y_train_1_false, X_test_1_false, y_test_1_false, M_true_1_false = create_synth_joint(
    n=data_n, d=1, m_test=test_n, gamma=gamma_gen, var=1.0, rotate=False, seed=0
)
X_train_2_true, y_train_2_true, X_test_2_true, y_test_2_true, M_true_2_true = create_synth_joint(
    n=data_n, d=2, m_test=test_n, gamma=gamma_gen, var=1.0, rotate=True, seed=0
)
X_train_2_false, y_train_2_false, X_test_2_false, y_test_2_false, M_true_2_false = create_synth_joint(
    n=data_n, d=2, m_test=test_n, gamma=gamma_gen, var=1.0, rotate=False, seed=0
)
X_train_3_true, y_train_3_true, X_test_3_true, y_test_3_true, M_true_3_true = create_synth_joint(
    n=data_n, d=3, m_test=test_n, gamma=gamma_gen, var=1.0, rotate=True, seed=0
)
X_train_3_false, y_train_3_false, X_test_3_false, y_test_3_false, M_true_3_false = create_synth_joint(
    n=data_n, d=3, m_test=test_n, gamma=gamma_gen, var=1.0, rotate=False, seed=0
)
X_train_5_true, y_train_5_true, X_test_5_true, y_test_5_true, M_true_5_true = create_synth_joint(
    n=data_n, d=5, m_test=test_n, gamma=gamma_gen, var=1.0, rotate=True, seed=0
)
X_train_5_false, y_train_5_false, X_test_5_false, y_test_5_false, M_true_5_false = create_synth_joint(
    n=data_n, d=5, m_test=test_n, gamma=gamma_gen, var=1.0, rotate=False, seed=0
)

X_train = torch.tensor(X_train_5_true, dtype=torch.float32)
y_train = torch.tensor(y_train_5_true, dtype=torch.float32)
K_true = K_mah(X1=X_train.numpy(), M=M_true_5_true, gamma=gamma_gen, var=1.0)
X_test = torch.tensor(X_test_5_true, dtype=torch.float32)
y_test = torch.tensor(y_test_5_true, dtype=torch.float32)

likelihood = gpytorch.likelihoods.GaussianLikelihood()
kernel = MahalanobisLaplaceKernel(input_dim=X_train.shape[1], full_metric=False)
model = ExactGPModel(X_train, y_train, likelihood, kernel)


model.train(); likelihood.train()
optimizer = torch.optim.Adam(model.parameters(), lr=0.05)
mll = gpytorch.mlls.ExactMarginalLogLikelihood(likelihood, model)

list_loss = []
list_allignment_gp = []
list_rmse_test = []
list_rmse_train = []

# add the alignment of the initial kernel
with torch.no_grad():
    K_gp = model.covar_module.base_kernel(X_train, X_train).to_dense()
    list_allignment_gp.append(kernel_alignment(K_true, K_gp.cpu().numpy()))


for i in range(T):
    model.train(); likelihood.train()
    optimizer.zero_grad()
    out = model(X_train)
    loss = -mll(out, y_train)   # negative log marginal likelihood
    loss.backward()
    optimizer.step()
    list_loss.append(loss.item())
    with torch.no_grad():
        model.eval(); likelihood.eval()
        K_gp = model.covar_module.base_kernel(X_train, X_train).to_dense()
        list_allignment_gp.append(kernel_alignment(K_true, K_gp.cpu().numpy()))
        pred_test = likelihood(model(X_test))  # or X_test
        mean_test = pred_test.mean 
        rmse_test = torch.sqrt(torch.mean((y_test - mean_test)**2))
        list_rmse_test.append(rmse_test.item())
        pred_train = likelihood(model(X_train))  # or X_test
        mean_train = pred_train.mean
        rmse_train = torch.sqrt(torch.mean((y_train - mean_train)**2))
        list_rmse_train.append(rmse_train.item())

model.eval(); likelihood.eval()
with torch.no_grad():
    pred = likelihood(model(X_train))  # or X_test
    mean = pred.mean
    var  = pred.variance

@torch.no_grad()
def trained_kernel_matrix(Xc):
    # get the learned kernel matrix on Xc
    model.eval()
    return model.covar_module.base_kernel(Xc, Xc).to_dense()

K_gp = trained_kernel_matrix(X_train)      # or any comparison set Xc
# K_rfm = torch.tensor(K_rfm_np, dtype=K_gp.dtype)
K_gp_np = K_gp.cpu().numpy()


print("Alignment(true, GP):", kernel_alignment(K_true, K_gp_np))

with torch.no_grad():
    gamma = model.covar_module.base_kernel.gamma.item()
    if kernel.full_metric:
        L = model.covar_module.base_kernel._L()
        M = (L @ L.T).cpu().numpy()
    else:
        w = model.covar_module.base_kernel.raw_w_constraint.transform(
                model.covar_module.base_kernel.raw_w)
        M = torch.diag(w**2).cpu().numpy()

# M is your learned Mahalanobis matrix
# create a kernel matrix with it
K_learned = K_mah(X1=X_train.numpy(), M=M, gamma=gamma, var=1.0)
print("Alignment(true, learned):", kernel_alignment(K_true, K_learned))

# plot the loss and alignment over iterations, 2 different plots
plt.figure(figsize=(20,6))
plt.subplot(1,3,1)
plt.plot(list_loss, label='Negative Log Marginal Likelihood', color='orange', marker='o')
plt.tight_layout()
plt.ylabel("NLML")
plt.xlabel("Iteration")
# plt.ylim(0.5, 1.)
plt.grid()
plt.legend()
plt.subplot(1,3,2)
plt.plot(list_allignment_gp, label='Kernel Alignment (GP)', color='blue', marker='x')
plt.legend()
plt.suptitle("Training Exact GP with Mahalanobis Kernel")
plt.tight_layout()
plt.ylabel("Alignment")
plt.xlabel("Iteration")
plt.ylim(0.85,1)
plt.grid()
plt.subplot(1,3,3)
plt.plot(list_rmse_test, label='Test RMSE (GP)', color='green', marker='s')
plt.plot(list_rmse_train, label='Train RMSE (GP)', color='red', marker='s')
plt.legend()
plt.tight_layout()
plt.ylabel("Test RMSE")
plt.xlabel("Iteration")
# plt.ylim(0.0, 0.6)
plt.grid()
plt.show()

