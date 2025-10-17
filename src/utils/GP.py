from gpytorch.kernels import Kernel
from gpytorch.constraints import Positive
import torch, gpytorch
import math
from tqdm import trange
import numpy as np

def softplus_inv(y):
    return math.log(math.exp(y) - 1.0)

class MahalanobisLaplaceKernel(Kernel):
    """MahalanobisLaplaceKernel(input_dim, full_metric=True)

    Laplace (exponential) kernel using a learnable Mahalanobis metric:
        k(x, x') = exp(-gamma * sqrt((x-x')^T M (x-x')))

    M is guaranteed positive-definite and parameterized either as:
      - full_metric=True: M = L L^T, L is lower-triangular (learned packed raw_tril)
      - full_metric=False: M = diag(w^2), w is a learned positive vector (raw_w)

    Key points
    - gamma is a positive scalar (raw_gamma -> constraint/softplus).
    - L (or w) is scaled so trace(M) == input_dim to avoid scale identifiability
      with gamma.
    - Numerical safeguards: softplus on diagonals, tiny jitter, epsilons in
      normalizations; metric_matrix() returns a symmetrized M.
    - forward(x1, x2, diag=False) transforms inputs by L or w, computes pairwise
      Euclidean distances, and returns exp(-gamma * distance). If diag=True
      returns a vector of ones for identical inputs.

    Learnable parameters (registered): raw_gamma, raw_tril (if full), raw_w (if diag).
    """

    is_stationary = True
    def __init__(self, input_dim, full_metric=True):
        super().__init__()
        self.input_dim = input_dim
        # uncomment these 2 lines if you want to learn gamma too
        raw = torch.tensor(softplus_inv(1.0), dtype=torch.float64) # initialize gamma to 1.0 (since there is a softplus transform)
        self.register_parameter("raw_gamma", torch.nn.Parameter(raw))
        self.register_constraint("raw_gamma", Positive())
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
        L[idx, idx] = torch.nn.functional.softplus(L[idx, idx]) + 1e-6 # positive diag (optional), add a small jitter to preserve SPD

        # scale L so that M = L L^T has trace d
        M_tmp = L @ L.T
        s = (d / (torch.trace(M_tmp) + 1e-12)).sqrt()  # scale so that trace(M)=d
        return L * s # scale L by s, so that M = L L^T has trace d
    
    @torch.no_grad()
    def metric_matrix(self):
        """ Returns the learned metric matrix M"""
        if self.full_metric:
            L = self._L()
            M = L @ L.T
        else:
            w = self.raw_w_constraint.transform(self.raw_w) + 1e-6 # >0. Add a small jitter to avoid numerical issues and preserve SPD
            w = (self.input_dim / (w.pow(2).sum() + 1e-12)).sqrt() * w  # scale w so that trace(M)=d
            M = torch.diag(w**2) # since in the forward we scale by w, w=1/ls, so M = diag(w^2) = diag(1/ls^2) 
        return 0.5 * (M + M.T)  # make sure M is symmetric

    def forward(self, x1, x2, diag=False, **params):
        """
        Computes the Mahalanobis Laplace kernel between x1 and x2:
            k(x1, x2) = exp(-gamma * sqrt((x1-x2)^T M (x1-x2)))
        where M is the learned metric matrix.
        If diag=True, returns only the diagonal elements (for identical inputs).
        """
        if self.full_metric: # If using full metric, compute L such that M = L L^T
            L = self._L()
            x1t, x2t = x1 @ L, x2 @ L # transform inputs by L, so that M = L L^T
        else: # If using diagonal metric, compute w such that M = diag(w^2)
            w = self.raw_w_constraint.transform(self.raw_w)  # >0
            w = (self.input_dim / (w.pow(2).sum() + 1e-12)).sqrt() * w  # scale w so that trace(M)=d
            x1t, x2t = x1 * w, x2 * w # scale each dimension

        if diag:
            # For x1==x2, distance is zero → kernel diag is 1
            # GPyTorch only calls diag when x1==x2 in practice.
            return x1t.new_ones(x1t.shape[-2]) # shape (n,)

        diff = x1t.unsqueeze(-2) - x2t.unsqueeze(-3)     # [n1, n2, d]
        dist = torch.linalg.vector_norm(diff, ord=2, dim=-1)
        return torch.exp(-self.gamma * dist)
        # return torch.exp(- dist) 

class ExactGPModel(gpytorch.models.ExactGP):
    """Exact GP model with Mahalanobis Laplace Kernel."""
    def __init__(self, X, y, likelihood, base_kernel):
        super().__init__(X, y, likelihood)
        self.mean_module = gpytorch.means.ZeroMean()
        self.covar_module = gpytorch.kernels.ScaleKernel(base_kernel)  # adds signal variance

    def forward(self, x):
        mean = self.mean_module(x)
        cov = self.covar_module(x)
        return gpytorch.distributions.MultivariateNormal(mean, cov)


# @njit(parallel=True, fastmath=True)
def train_gp(T, X_train, y_train, X_test=None, y_test=None, full_metric=False, K_true=None):
    """
    Train a Gaussian Process (Exact GP) with a Mahalanobis–Laplace kernel and return the trained model plus diagnostics.
    Args:
        T (int): Maximum number of training iterations.
        X_train (torch.Tensor): Training inputs, shape (n, d).
        y_train (torch.Tensor): Training targets, shape (n,) or (n, 1). If (n,1) it will be flattened.
        X_test (torch.Tensor, optional): Optional test inputs used to compute RMSE during training.
        y_test (torch.Tensor, optional): Optional test targets used to compute RMSE during training.
        full_metric (bool, optional): If True, learn a full metric matrix M for the Mahalanobis kernel;
                                      otherwise a restricted (e.g. diagonal) metric is used. Default False.
        K_true (optional): Placeholder for a ground-truth kernel (not used by this function).
    Returns:
        tuple: (model, likelihood, K_gp_np, list_loss, M_gp, gamma)
            - model: Trained gpytorch ExactGPModel (set to eval mode on return).
            - likelihood: Trained gpytorch GaussianLikelihood.
            - K_gp_np (np.ndarray): Learned kernel/covariance matrix on X_train as a NumPy array.
            - list_loss (list[float]): Negative marginal log likelihood values recorded each iteration.
            - M_gp (torch.Tensor): Learned metric matrix from the kernel.
            - gamma (float): Learned kernel scale parameter (scalar).
    Notes:
        - The function sets torch default dtype to float64.
        - It flattens targets of shape (n,1) to (n,).
        - Uses Adam optimizer and records an initial RMSE (train and optionally test) before training.
        - Implements simple early stopping (patience=30) and restores the best model state.
    """

    # make sure y_train is of shape (n,)
    torch.set_default_dtype(torch.float64)
    if len(y_train.shape) > 1 and y_train.shape[1] == 1:
        y_train = y_train.flatten()
    if X_test is not None and y_test is not None and len(y_test.shape) > 1 and y_test.shape[1] == 1:
        y_test = y_test.flatten()

    patience = 30 # patience for early stopping
    best_loss = float('inf')
    wait = 0

    likelihood = gpytorch.likelihoods.GaussianLikelihood()
    kernel = MahalanobisLaplaceKernel(input_dim=X_train.shape[1], full_metric=full_metric) # define kernel with learnable metric matrix M
    model = ExactGPModel(X_train, y_train, likelihood, kernel)


    model.train(); likelihood.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.05)
    # scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=10, threshold=1e-4, min_lr=1e-6, verbose=True)
    mll = gpytorch.mlls.ExactMarginalLogLikelihood(likelihood, model)

    list_loss = []
    list_rmse_test = []
    list_rmse_train = []

    # add the initial RMSE with initial M (identity matrix)
    with torch.no_grad():
        model.eval(); likelihood.eval()
        if X_test is not None and y_test is not None:
            pred_test = likelihood(model(X_test))  # or X_test
            mean_test = pred_test.mean 
            rmse_test = torch.sqrt(torch.mean((y_test - mean_test)**2))
            list_rmse_test.append(rmse_test.item())

        pred_train = likelihood(model(X_train))  # or X_test
        mean_train = pred_train.mean
        rmse_train = torch.sqrt(torch.mean((y_train - mean_train)**2))
        list_rmse_train.append(rmse_train.item())
        
    model.train(); likelihood.train()
    for i in trange(T, desc="GP Training"):
        # model.train(); likelihood.train()
        optimizer.zero_grad()
        out = model(X_train)
        loss = -mll(out, y_train)   # negative log marginal likelihood
        loss.backward()
        optimizer.step()
        # scheduler.step(loss)
        list_loss.append(loss.item())
        # early stopping 
        if loss.item() < best_loss - 1e-6:  # a small threshold to avoid stopping too early
            best_loss = loss.item()
            wait = 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

        else:
            wait += 1
            if wait >= patience:
                print(f"Early stopping at iteration {i+1}")
                if 'best_state' in locals():
                    model.load_state_dict(best_state, strict=True)
                break
        

    model.eval(); likelihood.eval()
    # with torch.no_grad():
    #     pred = likelihood(model(X_train))  # or X_test
    #     mean = pred.mean
    #     var  = pred.variance

    @torch.no_grad()
    def trained_kernel_matrix(Xc):
        # get the learned kernel matrix on Xc
        model.eval()
        return model.covar_module.base_kernel(Xc, Xc).to_dense()

    K_gp = trained_kernel_matrix(X_train)      # or any comparison set Xc
    # K_rfm = torch.tensor(K_rfm_np, dtype=K_gp.dtype)
    K_gp_np = K_gp.cpu().numpy()
    M_gp = model.covar_module.base_kernel.metric_matrix()

    gamma = model.covar_module.base_kernel.gamma.detach().cpu().numpy().item()

    return model, likelihood, K_gp_np, list_loss, M_gp, gamma