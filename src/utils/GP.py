from gpytorch.kernels import Kernel
from gpytorch.constraints import Positive
import torch, gpytorch
from utils import kernel_alignment, create_synth_joint, K_mah
import numpy as np
import math
from torch.nn.functional import softplus    
from tqdm import trange

def softplus_inv(y):
    return math.log(math.exp(y) - 1.0)

class MahalanobisLaplaceKernel(Kernel):
    is_stationary = True
    def __init__(self, input_dim, full_metric=True):
        super().__init__()
        self.input_dim = input_dim
        # uncomment these 2 lines if you want to learn gamma too
        # self.register_parameter("raw_gamma", torch.nn.Parameter(torch.ones(1)))
        # self.register_constraint("raw_gamma", Positive())
        self.full_metric = full_metric
        
        if full_metric:
            # initialize the lower-triangular L of M = L L^T to identity matrix
            tril_size = input_dim * (input_dim + 1) // 2
            raw_init = torch.zeros(tril_size)
            # set diagonal entries so that softplus(diag) = 1
            i, j = torch.tril_indices(input_dim, input_dim)
            diag_positions = [k for k,(r,c) in enumerate(zip(i.tolist(), j.tolist())) if r==c]
            for pos in diag_positions:
                raw_init[pos] = softplus_inv(1.0)   # circa 0.541 (to initialize diag of L to 1.0)
            self.register_parameter("raw_tril", torch.nn.Parameter(raw_init))

        else:
            # initialize the diagonal w of M = diag(w^2) to ones
            # so that M starts as identity matrix
            raw_init = torch.full((input_dim,), softplus_inv(1.0))
            self.register_parameter("raw_w", torch.nn.Parameter(raw_init))
            self.register_constraint("raw_w", Positive())


    @property
    def gamma(self):
        return self.raw_gamma_constraint.transform(self.raw_gamma)

    def _L(self):
        d = self.input_dim
        L = self.raw_tril.new_zeros(d, d)  # match device/dtype of params
        i, j = torch.tril_indices(d, d)
        L[i, j] = self.raw_tril
        idx = torch.arange(d, device=L.device)
        L[idx, idx] = torch.nn.functional.softplus(L[idx, idx])  # positive diag (optional)
        return L

    @property
    @torch.no_grad()
    def metric_matrix(self):
        """ Returns the learned metric matrix M"""
        if self.full_metric:
            L = self._L()
            M = L @ L.T
        else:
            w = self.raw_w_constraint.transform(self.raw_w)  # >0
            M = torch.diag(w**2)
        return 0.5 * (M + M.T)  # make sure M is symmetric

    def forward(self, x1, x2, diag=False, **params):
        if self.full_metric: # If using full metric, compute L such that M = L L^T
            L = self._L()
            x1t, x2t = x1 @ L, x2 @ L # transform inputs by L, so that M = L L^T
        else: # If using diagonal metric, compute w such that M = diag(w^2)
            w = self.raw_w_constraint.transform(self.raw_w)  # >0
            x1t, x2t = x1 * w, x2 * w # scale each dimension

        if diag:
            # For x1==x2, distance is zero → kernel diag is 1
            # GPyTorch only calls diag when x1==x2 in practice.
            return x1t.new_ones(x1t.shape[-2]) # shape (n,)

        diff = x1t.unsqueeze(-2) - x2t.unsqueeze(-3)     # [n1, n2, d]
        dist = torch.linalg.vector_norm(diff, ord=2, dim=-1)
        # return torch.exp(-self.gamma * dist)
        return torch.exp(- dist) # sinece gamma is not trained in RFM let's fix it to 1.0, to update later if needed by uncommenting the above line and commenting this one

class ExactGPModel(gpytorch.models.ExactGP):
    def __init__(self, X, y, likelihood, base_kernel):
        super().__init__(X, y, likelihood)
        self.mean_module = gpytorch.means.ZeroMean()
        self.covar_module = gpytorch.kernels.ScaleKernel(base_kernel)  # adds signal variance

    def forward(self, x):
        mean = self.mean_module(x)
        cov = self.covar_module(x)
        return gpytorch.distributions.MultivariateNormal(mean, cov)



def train_gp(T, X_train, y_train, X_test=None, y_test=None, full_metric=False, K_true=None):
    # make sure y_train is of shape (n,)
    if len(y_train.shape) > 1 and y_train.shape[1] == 1:
        y_train = y_train.flatten()
    if X_test is not None and y_test is not None and len(y_test.shape) > 1 and y_test.shape[1] == 1:
        y_test = y_test.flatten()

    likelihood = gpytorch.likelihoods.GaussianLikelihood()
    kernel = MahalanobisLaplaceKernel(input_dim=X_train.shape[1], full_metric=full_metric) # define kernel with learnable metric matrix M
    model = ExactGPModel(X_train, y_train, likelihood, kernel)


    model.train(); likelihood.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.05)
    mll = gpytorch.mlls.ExactMarginalLogLikelihood(likelihood, model)

    list_loss = []
    # list_allignment_gp = []
    list_rmse_test = []
    list_rmse_train = []
    best_M = None
    best_rmse = float("inf")

    # add the alignment of the initial kernel
    # with torch.no_grad():
    #     K_gp = model.covar_module.base_kernel(X_train, X_train).to_dense()
    #     if K_true is not None:
    #         list_allignment_gp.append(kernel_alignment(K_true, K_gp.cpu().numpy()))

    # add the initial RMSE with initial M (identity matrix)
    with torch.no_grad():
        model.eval(); likelihood.eval()
        if X_test is not None and y_test is not None:
            pred_test = likelihood(model(X_test))  # or X_test
            mean_test = pred_test.mean 
            rmse_test = torch.sqrt(torch.mean((y_test - mean_test)**2))
            list_rmse_test.append(rmse_test.item())
            best_rmse = rmse_test.item()
            best_M = model.covar_module.base_kernel.metric_matrix.detach().cpu().numpy()

        pred_train = likelihood(model(X_train))  # or X_test
        mean_train = pred_train.mean
        rmse_train = torch.sqrt(torch.mean((y_train - mean_train)**2))
        list_rmse_train.append(rmse_train.item())
        
    model.train(); likelihood.train()
    # for i in range(T):
    for i in trange(T, desc="GP Training"):
        # model.train(); likelihood.train()
        optimizer.zero_grad()
        out = model(X_train)
        loss = -mll(out, y_train)   # negative log marginal likelihood
        loss.backward()
        optimizer.step()
        list_loss.append(loss.item())
        # early stopping if the loss does not decrease for 25 iterations, considering a tolerance of 1e-6
        if i > 25 and all(list_loss[-1] >= l + 1e-6 for l in list_loss[-25:]):
            print("Early stopping")
            break

        # model.eval(); likelihood.eval()
        # with torch.no_grad(), gpytorch.settings.fast_pred_var():
        #     # model.eval(); likelihood.eval()
        #     K_gp = model.covar_module.base_kernel(X_train, X_train).to_dense()
        #     if K_true is not None:
        #         list_allignment_gp.append(kernel_alignment(K_true, K_gp.cpu().numpy()))
        #     if X_test is not None and y_test is not None:
        #         pred_test = likelihood(model(X_test))  # or X_test
        #         mean_test = pred_test.mean 
        #         rmse_test = torch.sqrt(torch.mean((y_test - mean_test)**2))
        #         list_rmse_test.append(rmse_test.item())
        #         if rmse_test.item() < best_rmse:
        #             best_rmse = rmse_test.item()
        #             best_M = model.covar_module.base_kernel.metric_matrix.detach().cpu().numpy()

        #     pred_train = likelihood(model(X_train))  # or X_test
        #     mean_train = pred_train.mean
        #     rmse_train = torch.sqrt(torch.mean((y_train - mean_train)**2))
        #     list_rmse_train.append(rmse_train.item())

        #     if X_test is None or y_test is None:
        #         if rmse_train.item() < best_rmse:
        #             best_rmse = rmse_train.item()
        #             best_M = model.covar_module.base_kernel.metric_matrix.detach().cpu().numpy()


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
    
    M_gp = model.covar_module.base_kernel.metric_matrix.detach().cpu().numpy()

    return model, likelihood, K_gp_np, list_loss, M_gp