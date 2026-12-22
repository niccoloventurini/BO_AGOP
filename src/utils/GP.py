from gpytorch.kernels import Kernel
from gpytorch.constraints import Positive
import torch, gpytorch
import math
from tqdm import trange
import numpy as np
from .kernel_alignment import kernel_alignment_yy_centered
from scipy.optimize import linear_sum_assignment
from .wasserstein_func import sqrtm_psd
from gpytorch.constraints import Interval 

def project_to_spd(M, eps=None):
    """
    Project a symmetric matrix M to the nearest Symmetric Positive Definite (SPD) matrix.
    """
    # eigendecomp and clip eigenvalues
    original_dtype = M.dtype
    M = M.to(torch.double)
    w,U = torch.linalg.eigh((M + M.T)/2)
    if eps is None:
        # default eps
        eps = 1e-8 * max(w.max(), 1.0)
    w_clipped = torch.clamp(w, eps, None)  # ensure eigenvalues >= eps
    
    spd_M = U @ torch.diag(w_clipped) @ U.T
    spd_M = spd_M.to(original_dtype)
    return spd_M

def softplus_inv(y):
    """Inverse of softplus, log(exp(y) - 1) = y + log(1 - exp(-y)), stable for any y > 0.
    (2026-12-16: before, y was capped at 20, so a GP-RFM gamma > 20 was silently initialised at 20.)"""
    if y <= 0:
        y = 1e-6
    return y + math.log(-math.expm1(-y))


def sqrtm_psd_t(M):
    """Symmetric square root of a PSD matrix, in the dtype of M; eigenvalues clipped at 1e-8 as in
    rfm_torch.kernel_matrix (Matern)."""
    w, V = torch.linalg.eigh(0.5 * (M + M.T))
    return (V * w.clamp_min(1e-8).sqrt()) @ V.T


class MetricTransformKernel(Kernel):
    """k(x, x') = base_kernel(sqrt(M) x, sqrt(M) x') for a fixed metric M.

    The metric lives inside the kernel (buffer sqrt_M), so a copy of covar_module (e.g. passed to BoTorch's
    SingleTaskGP) carries M. 2026-12-16: before, the transform was applied in ExactGPModel_RFM.forward, and the
    SingleTaskGP built from deepcopy(covar_module) used the Matern kernel on the raw inputs (M lost).
    sqrt_M is a buffer, not a parameter: it follows .to(dtype/device) and is never trained.
    """

    def __init__(self, base_kernel, M, **kwargs):
        super().__init__(**kwargs)
        self.base_kernel = base_kernel
        M = torch.as_tensor(M)
        if not M.is_floating_point():
            M = M.to(torch.float64)
        self.register_buffer("sqrt_M", sqrtm_psd_t(M))

    @property
    def is_stationary(self) -> bool:
        return self.base_kernel.is_stationary

    @property
    def lengthscale(self):  # for diagnostics (e.g. benchmark.kernel_hparams)
        return getattr(self.base_kernel, "lengthscale", None)

    def metric_matrix(self):
        return self.sqrt_M @ self.sqrt_M.T

    def forward(self, x1, x2, diag=False, **params):
        S = self.sqrt_M.to(dtype=x1.dtype, device=x1.device)
        return self.base_kernel.forward(x1 @ S.T, x2 @ S.T, diag=diag, **params)

class MahalanobisLaplaceKernel(Kernel):
    """MahalanobisLaplaceKernel(input_dim, full_metric=True, M_true=None, trace_norm=True, squared=False)

    Laplace (exponential) kernel using a learnable Mahalanobis metric:
        k(x, x') = exp(-gamma * sqrt((x-x')^T M (x-x')))
    or if squared=True:
        k(x, x') = exp(-gamma * (x-x')^T M (x-x'))

    M is guaranteed positive-definite and parameterized either as:
    - full_metric=True: M = L L^T, L is lower-triangular (learned packed raw_tril)
    - full_metric=False: M = diag(w^2), w is a learned positive vector (raw_w)

    Parameters
    ----------
    input_dim : int
        Input dimensionality.
    full_metric : bool, default=True
        If True, learn full metric matrix M; if False, learn diagonal metric.
    M_true : array-like, optional
        If provided, uses this fixed metric instead of learning (registered as buffer).
    trace_norm : bool, default=True
        If True, normalize so trace(M) = input_dim to avoid scale identifiability with gamma.
    squared : bool, default=False
        If True, uses squared Mahalanobis distance (no sqrt).

    Key points
    ----------
    - gamma is a positive scalar (raw_gamma -> constraint/softplus).
    - L (or w) is scaled so trace(M) == input_dim when trace_norm=True.
    - If M_true is provided, it overrides the learned metric (fixed during training).
    - Numerical safeguards: softplus on diagonals, tiny jitter (1e-6), epsilons in
    normalizations; metric_matrix() returns a symmetrized M.
    - forward(x1, x2, diag=False) transforms inputs by L or w, computes pairwise
    distances, and returns exp(-gamma * distance). If diag=True returns a vector
    of ones for identical inputs.

    Learnable parameters (registered)
    ----------------------------------
    raw_gamma : always registered (even when M_true is used)
    raw_tril : if full_metric=True (lower-triangular packed)
    raw_w : if full_metric=False (positive diagonal weights)
    """
    
    is_stationary = True # this kernel depends only on x-x', not on absolute location
    def __init__(self, input_dim, full_metric=True, M_true=None, trace_norm=True, squared=False, **kwargs):
        super().__init__()
        dtype = torch.float32
        self.input_dim = input_dim
        # uncomment these 2 lines if you want to learn gamma too
        raw = torch.tensor(softplus_inv(1.0), dtype=dtype) # initialize gamma to 1.0 (since there is a softplus transform)
        self.register_parameter("raw_gamma", torch.nn.Parameter(raw))
        self.register_constraint("raw_gamma", Positive())
        self.full_metric = full_metric
        self.trace_norm = trace_norm  # always normalize trace(M) = d
        self.squared = squared
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        if full_metric:
            # initialize the lower-triangular L of M = L L^T to identity matrix
            tril_size = input_dim * (input_dim + 1) // 2
            raw_init = torch.zeros(tril_size, dtype=dtype, device=device)
            # set diagonal entries so that softplus(diag) = 1
            i, j = torch.tril_indices(input_dim, input_dim)
            diag_positions = [k for k,(r,c) in enumerate(zip(i.tolist(), j.tolist())) if r==c]
            for pos in diag_positions:
                raw_init[pos] = softplus_inv(1.0)   # circa 0.541 (to initialize diag of L to 1.0)
            self.register_parameter("raw_tril", torch.nn.Parameter(raw_init))

        else:
            # initialize the diagonal w of M = diag(w^2) to ones
            # so that M starts as identity matrix
            raw_init = torch.full((input_dim,), softplus_inv(1.0), dtype=dtype, device=device)
            self.register_parameter("raw_w", torch.nn.Parameter(raw_init))
            self.register_constraint("raw_w", Positive())

        if M_true is not None:
            M_true = torch.as_tensor(M_true, dtype=self.raw_gamma.dtype, device=self.raw_gamma.device)  # ensure correct dtype and device
            self.register_buffer("M_true", M_true)               # <-- buffer!
        else:
            self.M_true = None

    @property
    def gamma(self):
        # gamma is always learnable, even if M_true is provided (since it can still scale the distance)
        return self.raw_gamma_constraint.transform(self.raw_gamma)

    def _L(self):
        """ Returns the lower-triangular matrix L such that M = L L^T """
        d = self.input_dim
        L = self.raw_tril.new_zeros(d, d)  # match device/dtype of params, create zero matrix
        i, j = torch.tril_indices(d, d) # get indices for lower-triangular
        L[i, j] = self.raw_tril # fill lower-triangular part
        idx = torch.arange(d, device=L.device) # indices for diagonal
        L[idx, idx] = torch.nn.functional.softplus(L[idx, idx]) + 1e-6 # positive diag (optional), add a small jitter to preserve SPD

        # scale L so that M = L L^T has trace d
        M_tmp = L @ L.T 
        if self.trace_norm:
            s = (d / (torch.trace(M_tmp) + 1e-12)).sqrt()  # scale so that trace(M)=d
            return L * s # scale L by s, so that M = L L^T has trace d
        else:
            return L
    
    @torch.no_grad()
    def metric_matrix(self):
        """ Returns the learned metric matrix M"""
        if self.full_metric:
            L = self._L()
            M = L @ L.T
        else:
            w = self.raw_w_constraint.transform(self.raw_w) + 1e-6 # >0. Add a small jitter to avoid numerical issues and preserve SPD
            if self.trace_norm:
                w = (self.input_dim / (w.pow(2).sum() + 1e-12)).sqrt() * w  # scale w so that trace(M)=d
            M = torch.diag(w**2) # since in the forward we scale by w, w=1/ls, so M = diag(w^2) = diag(1/ls^2) 

        if self.M_true is not None:
            return self.M_true
        
        return 0.5 * (M + M.T)  # make sure M is symmetric

    @staticmethod
    def _metric_factor(M):
        """Return F such that M = F F^T (Cholesky, fallback to eigen-sqrt if M is only PSD)."""
        M = 0.5 * (M + M.T)
        L, info = torch.linalg.cholesky_ex(M)
        if int(info) == 0:
            return L
        w, U = torch.linalg.eigh(M)
        return U * w.clamp_min(0).sqrt()  # (U sqrt(w)) (U sqrt(w))^T = M

    def forward(self, x1, x2, diag=False, **params):
        """
        k(x1, x2) = exp(-gamma * ||x1 - x2||_M)   (or squared distance if squared=True).
        Uses M = F F^T, so (x1-x2)^T M (x1-x2) = ||x1 F - x2 F||^2, and GPyTorch's
        covar_dist (memory O(n1*n2) instead of O(n1*n2*d)).
        """
        if self.M_true is not None:            # fixed metric (e.g. learned by RFM)
            F = self._metric_factor(self.M_true)
            x1t, x2t = x1 @ F, x2 @ F
            square = self.squared
        elif self.full_metric:                 # learned full metric, M = L L^T
            L = self._L()
            x1t, x2t = x1 @ L, x2 @ L
            square = self.squared               # fixed 2026-12-14: before, False here (Laplace distance even for 'LaplaceSquared')
        else:                                  # learned diagonal metric, M = diag(w^2)
            w = self.raw_w_constraint.transform(self.raw_w)
            w = (self.input_dim / (w.pow(2).sum() + 1e-12)).sqrt() * w   # trace(M) = d
            x1t, x2t = x1 * w, x2 * w
            square = self.squared               # fixed 2026-12-14: before, False here (Laplace distance even for 'LaplaceSquared')

        dist = self.covar_dist(x1t, x2t, diag=diag, square_dist=square, **params)
        return torch.exp(-self.gamma * dist)

class ExactGPModel(gpytorch.models.ExactGP):
    """
    ExactGPModel - Exact Gaussian Process model wrapper for GPyTorch.

    Wraps a GPyTorch ExactGP with zero mean and supports multiple kernel types:
    - 'MahalanobisLaplace': Custom Mahalanobis-Laplace kernel with learnable metric M
    - 'LaplaceSquared': Squared variant of Mahalanobis-Laplace kernel  
    - 'Matern': Standard Matérn kernel (ν=1.5) with optional ARD (anisotropic lengthscales)

    All kernels are wrapped with ScaleKernel to learn signal variance (outputscale).

    Parameters
    ----------
    X : torch.Tensor
        Training inputs, shape (n, d).
    y : torch.Tensor
        Training targets, shape (n,).
    likelihood : gpytorch.likelihoods.Likelihood
        Likelihood function (typically GaussianLikelihood).
    base_kernel : gpytorch.kernels.Kernel, optional
        Pre-constructed kernel for MahalanobisLaplace or LaplaceSquared types.
    kernel_type : str, default='MahalanobisLaplace'
        Type of kernel: 'MahalanobisLaplace', 'LaplaceSquared', or 'Matern'.
    anisotropic : bool, default=True
        For Matern kernel only: if True, uses ARD (separate lengthscale per dimension).

    Notes
    -----
    - Uses ZeroMean prior for the mean function.
    - For Matern: constructs kernel internally with ν=1.5.
    - For MahalanobisLaplace/LaplaceSquared: expects base_kernel to be provided.
    """
    def __init__(self, X, y, likelihood, base_kernel=None, kernel_type='MahalanobisLaplace',anisotropic=True):
        super().__init__(X, y, likelihood)
        self.mean_module = gpytorch.means.ZeroMean()
        if kernel_type == 'Matern':
            if anisotropic:
                ard_lengths = X.shape[1]
            else:
                ard_lengths = None
            self.covar_module = gpytorch.kernels.ScaleKernel(gpytorch.kernels.MaternKernel(nu=1.5, ard_num_dims=ard_lengths))  # adds signal variance
            
        elif kernel_type == 'MahalanobisLaplace':
            self.covar_module = gpytorch.kernels.ScaleKernel(base_kernel)  # adds signal variance
        elif kernel_type == 'LaplaceSquared':
            self.covar_module = gpytorch.kernels.ScaleKernel(base_kernel)  # adds signal variance

    def forward(self, x):
        mean = self.mean_module(x)
        cov = self.covar_module(x)
        return gpytorch.distributions.MultivariateNormal(mean, cov)

def train_gp(T, X_train, y_train, X_test=None, y_test=None, full_metric=False, M_true=None, kernel_type='MahalanobisLaplace', trace_norm=True, align_yy_bool=False, rmse_train_bool=False, anisotropic=True, lr=0.01):
    """
    Train a Gaussian Process (Exact GP) with flexible kernel choices and return the trained model plus diagnostics.

    Supports three kernel types:
    - 'MahalanobisLaplace': Custom Mahalanobis-Laplace kernel with learnable metric M
    - 'LaplaceSquared': Squared variant of Mahalanobis-Laplace kernel
    - 'Matern': Standard Matérn kernel (ν=1.5) with optional ARD

    Parameters
    ----------
    T : int
        Maximum number of training iterations.
    X_train : torch.Tensor
        Training inputs, shape (n, d).
    y_train : torch.Tensor
        Training targets, shape (n,) or (n, 1). If (n, 1) it will be flattened.
    X_test : torch.Tensor, optional
        Test inputs for RMSE computation during training.
    y_test : torch.Tensor, optional
        Test targets for RMSE computation during training.
    full_metric : bool, default=False
        For Mahalanobis kernels: if True, learn full metric matrix M (via Cholesky);
        if False, learn diagonal metric (ARD-like).
    M_true : torch.Tensor or np.ndarray, optional
        Ground-truth metric matrix for alignment tracking (only for MahalanobisLaplace).
    kernel_type : str, default='MahalanobisLaplace'
        Kernel type: 'MahalanobisLaplace', 'LaplaceSquared', or 'Matern'.
    trace_norm : bool, default=True
        For Mahalanobis kernels: if True, normalize trace(M) = d to avoid scale identifiability.
    align_yy_bool : bool, default=False
        If True, track kernel alignment with yy^T during training.
    rmse_train_bool : bool, default=False
        If True, compute and track training RMSE at each iteration.
    anisotropic : bool, default=True
        For Matern kernel: if True, use ARD (separate lengthscale per dimension).

    Returns
    -------
    tuple : (model, likelihood, K_gp_np, list_loss, M_gp, gamma, list_rmse_train, 
            list_rmse_test, list_align_yy, list_angles, list_angles_weighted)
        model : ExactGPModel
            Trained GP model (in eval mode).
        likelihood : gpytorch.likelihoods.GaussianLikelihood
            Trained likelihood.
        K_gp_np : np.ndarray
            Learned kernel matrix on X_train, shape (n, n).
        list_loss : list[float]
            Negative marginal log likelihood values per iteration.
        M_gp : torch.Tensor or None
            Learned metric matrix M (None for Matern kernel).
        gamma : float or None
            Learned kernel scale parameter (None for Matern kernel).
        list_rmse_train : list[float]
            Training RMSE per iteration (if rmse_train_bool=True, else only initial value).
        list_rmse_test : list[float]
            Test RMSE per iteration (if X_test/y_test provided, else empty).
        list_align_yy : list[float]
            Kernel alignment with yy^T per iteration (if align_yy_bool=True, else empty).
        list_angles : list[float]
            Average eigenvector alignment with M_true (if M_true provided, else empty).
        list_angles_weighted : list[float]
            Eigenvalue-weighted eigenvector alignment (if M_true provided, else empty).

    Notes
    -----
    - Uses Adam optimizer (lr=0.01 by default, argument lr) with early stopping (patience=30).
    - Sets torch default dtype to float32.
    - Automatically moves data to GPU if available.
    - Restores best model state based on minimum loss before early stopping.
    """

    # make sure y_train is of shape (n,)
    torch.set_default_dtype(torch.float32)
    dtype  = torch.float32
    if len(y_train.shape) > 1 and y_train.shape[1] == 1:
        y_train = y_train.flatten()
    if X_test is not None and y_test is not None and len(y_test.shape) > 1 and y_test.shape[1] == 1:
        y_test = y_test.flatten()

    patience = 30 # patience for early stopping
    best_loss = float('inf')
    wait = 0

    likelihood = gpytorch.likelihoods.GaussianLikelihood()
    # if kernel_type == 'Matern':
    if kernel_type == 'MahalanobisLaplace':
        kernel = MahalanobisLaplaceKernel(input_dim=X_train.shape[1], full_metric=full_metric, trace_norm=trace_norm,squared=False) # define kernel with learnable metric matrix M
        model = ExactGPModel(X_train, y_train, likelihood, kernel)
    elif kernel_type == 'LaplaceSquared':
        kernel = MahalanobisLaplaceKernel(input_dim=X_train.shape[1], full_metric=full_metric, trace_norm=trace_norm, squared=True) # define kernel with learnable metric matrix M
        model = ExactGPModel(X_train, y_train, likelihood, kernel, kernel_type='LaplaceSquared')
    elif kernel_type == 'Matern':
        model = ExactGPModel(X_train, y_train, likelihood, kernel_type='Matern', anisotropic=anisotropic)
    else:
        raise ValueError("kernel_type must be 'MahalanobisLaplace', 'LaplaceSquared', or 'Matern'")

    model.train(); likelihood.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr) # basic Adam optimizer (thesis: lr = 0.01)
    mll = gpytorch.mlls.ExactMarginalLogLikelihood(likelihood, model) # marginal log likelihood

    list_loss = []
    list_align_yy = []
    list_rmse_test = []
    list_rmse_train = []
    list_angles = []
    list_angles_weighted = []
    y_train_np = y_train.cpu().numpy()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device); likelihood = likelihood.to(device)
    X_train = X_train.to(device)
    y_train = y_train.to(device)
    if X_test is not None and y_test is not None:
        X_test = X_test.to(device)
        y_test = y_test.to(device)

    # add the initial RMSE with initial M (identity matrix)
    with torch.no_grad():
        model.eval(); likelihood.eval()
        if X_test is not None and y_test is not None:
            pred_test = likelihood(model(X_test))  # or X_test
            mean_test = pred_test.mean 
            rmse_test = torch.sqrt(torch.mean((y_test - mean_test)**2))
            list_rmse_test.append(rmse_test.item())
       
        pred_train = likelihood(model(X_train))  # predictions on train set
        mean_train = pred_train.mean
        rmse_train = torch.sqrt(torch.mean((y_train - mean_train)**2)) # train RMSE
        list_rmse_train.append(rmse_train.item())

    if M_true is not None and kernel_type=='MahalanobisLaplace':
        # if M_true is provided, compute initial alignment of eigenvectors
        lam_t, eig_vecs_true = np.linalg.eigh(M_true)
        tmp_M = model.covar_module.base_kernel.metric_matrix().detach().cpu().numpy()
        _, eig_vecs_learned = np.linalg.eigh(tmp_M)
        S = np.abs(eig_vecs_true.T @ eig_vecs_learned)  # k x k, absolute cosines between basis vectors
        #  Hungarian: maximize -> minimize del costo negativo
        row, col = linear_sum_assignment(-S)
        matched_cos = S[row, col]
        avg_cos = matched_cos.mean()
        list_angles.append(avg_cos)
        
        avg_cos_weighted = np.average(matched_cos, weights=lam_t[row]/lam_t.sum())
        list_angles_weighted.append(avg_cos_weighted)
        
        
    # model.train(); likelihood.train()
    # for i in trange(T, desc="GP Training"):
    for i in range(T):
        model.train(); likelihood.train()
        optimizer.zero_grad()      # zero gradients
        out = model(X_train)    # forward pass
        loss = -mll(out, y_train)   # negative log marginal likelihood
        loss.backward()      # backpropagate
        optimizer.step()     # update parameters
        list_loss.append(loss.item()) 

        # compute the RMSE on train and test sets
        with torch.no_grad():
            model.eval(); likelihood.eval()
            # ensure to have everything in the same device
            X_train = X_train.to(device)
            y_train = y_train.to(device)
            if X_test is not None and y_test is not None:
                X_test = X_test.to(device)
                y_test = y_test.to(device)

            if rmse_train_bool:
                pred_train = likelihood(model(X_train))  # or X_test
                mean_train = pred_train.mean
                rmse_train = torch.sqrt(torch.mean((y_train - mean_train)**2))
                list_rmse_train.append(rmse_train.item())

            if align_yy_bool:
                # compute the alignment with yy and the train kernel
                K_gp = model.covar_module.base_kernel(X_train, X_train).to_dense()
                # compute the alignment, ensure both K_gp and y_train are on CPU and numpy
                K_gp_np = K_gp.cpu().numpy()
                align = kernel_alignment_yy_centered(K1=K_gp_np, y=y_train_np)
                list_align_yy.append(align)
                # list_align_yy.append(kernel_alignment_yy_centered(K1=K_gp, y=y_train))

            if X_test is not None and y_test is not None:
                pred_test = likelihood(model(X_test))  # or X_test
                mean_test = pred_test.mean 
                rmse_test = torch.sqrt(torch.mean((y_test - mean_test)**2))
                list_rmse_test.append(rmse_test.item())

            if M_true is not None and kernel_type=='MahalanobisLaplace':
                M_gp = model.covar_module.base_kernel.metric_matrix().detach().cpu().numpy()
                lam_h, eig_vecs_learned = np.linalg.eigh(M_gp)

                S = np.abs(eig_vecs_true.T @ eig_vecs_learned)  # k x k, absolute cosines between basis vectors
                #  Hungarian: maximize -> minimize negative cost
                row, col = linear_sum_assignment(-S)
                matched_cos = S[row, col]
                avg_cos = matched_cos.mean()
                list_angles.append(avg_cos)
                avg_cos_weighted = np.average(matched_cos, weights=lam_t[row]/lam_t.sum())
                list_angles_weighted.append(avg_cos_weighted)

        # early stopping 
        # define early stopping with a percentage of tolerance (to not hardcode 1e-6)
        atol = 10 * np.finfo(np.float32).eps * max(1.0, best_loss) # absolute tolerance for early stopping
        if best_loss == float('inf') or loss.item() < best_loss - atol:
            best_loss = loss.item()
            wait = 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

        else:
            wait += 1
            if wait >= patience:
                # print(f"Early stopping at iteration {i+1}")
                if 'best_state' in locals():
                    model.load_state_dict(best_state, strict=True)
                break
        

    model.eval(); likelihood.eval()

    @torch.no_grad()
    def trained_kernel_matrix(Xc):
        # get the learned kernel matrix on Xc
        model.eval()
        return model.covar_module.base_kernel(Xc, Xc).to_dense()

    K_gp = trained_kernel_matrix(X_train)      # or any comparison set Xc
    K_gp_np = K_gp.cpu().numpy()

    if kernel_type=='MahalanobisLaplace' or kernel_type=='LaplaceSquared':
        gamma = model.covar_module.base_kernel.gamma.detach().cpu().numpy().item()
        M_gp = model.covar_module.base_kernel.metric_matrix()
    else:
        gamma = None
        M_gp = None
        
    return model, likelihood, K_gp_np, list_loss, M_gp, gamma, list_rmse_train, list_rmse_test, list_align_yy, list_angles, list_angles_weighted



class ExactGPModel_RFM(gpytorch.models.ExactGP):
    """
    ExactGPModel_RFM - Exact GP model wrapper that uses a fixed (RFM-learned) metric.

    Wraps a GPyTorch ExactGP with zero mean and supports multiple kernel types.
    Unlike ExactGPModel, this class uses a pre-learned metric matrix M_ (from Recursive Feature Machines) that is fixed during GP training.

    Supported kernel types:
    - 'MahalanobisLaplace': Custom Mahalanobis-Laplace kernel with fixed metric M_
    - 'LaplaceSquared': Squared variant of Mahalanobis-Laplace kernel with fixed metric M_
    - 'Matern': Standard Matérn kernel (ν=1.5) with input transformation via sqrt(M_)

    All kernels are wrapped with ScaleKernel to learn signal variance (outputscale).

    Parameters
    ----------
    X : torch.Tensor
        Training inputs, shape (n, d).
    y : torch.Tensor
        Training targets, shape (n,).
    likelihood : gpytorch.likelihoods.Likelihood
        Likelihood function (typically GaussianLikelihood).
    base_kernel : gpytorch.kernels.Kernel
        Pre-constructed kernel (MahalanobisLaplaceKernel, ScaleKernel, etc.).
    kernel_type : str, default='MahalanobisLaplace'
        Type of kernel: 'MahalanobisLaplace', 'LaplaceSquared', or 'Matern'.
    M_ : torch.Tensor or np.ndarray, optional
        Fixed metric matrix (required for Matern, used for alignment in MahalanobisLaplace).

    Notes
    -----
    - Uses ZeroMean prior for the mean function.
    - For Matern: the base kernel is wrapped in a MetricTransformKernel (buffer sqrt(M_), inputs x @ sqrt(M_)^T),
      inside covar_module, unless base_kernel already contains one.
    - For MahalanobisLaplace/LaplaceSquared: M_ is set as M_true (fixed buffer) in the base kernel.
    - The metric M_ is NOT learned during training; only gamma, outputscale, and noise are learned.
    """
    def __init__(self, X, y, likelihood, base_kernel, kernel_type='MahalanobisLaplace', M_=None):
        super().__init__(X, y, likelihood)
        self.mean_module = gpytorch.means.ZeroMean()
        if kernel_type == 'Matern':
            # For Matern we expect a fully constructed ScaleKernel (passed as base_kernel). The metric is applied
            # inside the kernel (MetricTransformKernel), so that copies of covar_module carry M (2026-12-16).
            has_metric = any(isinstance(m, MetricTransformKernel) for m in base_kernel.modules())
            if not has_metric:
                if M_ is None:
                    raise ValueError("Matern: M_ is required (or a kernel containing a MetricTransformKernel)")
                M_ = torch.as_tensor(M_)
                inner = base_kernel.base_kernel if isinstance(base_kernel, gpytorch.kernels.ScaleKernel) else base_kernel
                wrapped = MetricTransformKernel(inner, M_.to(dtype=X.dtype, device=X.device))
                if isinstance(base_kernel, gpytorch.kernels.ScaleKernel):
                    base_kernel.base_kernel = wrapped
                else:
                    base_kernel = wrapped
            self.covar_module = base_kernel
            self.kernel_type = 'Matern'
        elif kernel_type == 'MahalanobisLaplace':
            # For the custom Laplace kernel we construct a ScaleKernel wrapping it
            self.covar_module = gpytorch.kernels.ScaleKernel(base_kernel)  # adds signal variance
            self.kernel_type = 'MahalanobisLaplace'
        elif kernel_type == 'LaplaceSquared':
            self.covar_module = gpytorch.kernels.ScaleKernel(base_kernel)  # adds signal variance
            self.kernel_type = 'LaplaceSquared'

        self.base_kernel = base_kernel

    def forward(self, x):
        """
        Forward pass: prior mean and covariance at x.

        The fixed metric M_ is part of covar_module for every kernel type: M_true buffer of the
        MahalanobisLaplaceKernel, sqrt_M buffer of the MetricTransformKernel for Matern (2026-12-16; before, the
        Matern transform x @ sqrt(M_)^T was applied here, outside covar_module).

        Parameters
        ----------
        x : torch.Tensor
            Input tensor, shape (n, d).

        Returns
        -------
        gpytorch.distributions.MultivariateNormal
            Posterior GP distribution with mean and covariance.

        Notes
        -----
        - The fixed metric M_ is never updated during training (buffer, not a parameter).
        """
        mean = self.mean_module(x)
        cov = self.covar_module(x)
        return gpytorch.distributions.MultivariateNormal(mean, cov)


def get_gpy_model(Xtr, ytr, M_, gamma_, var_=1.0, nu=1.5, no_noise=False, kernel_type='MahalanobisLaplace', trace_norm=True, it=75, matern_ls='one'):    
    """
    Create and train a GP model with fixed RFM-learned metric.

    Constructs an ExactGPModel_RFM with a pre-learned metric matrix M_ from RFM training,
    then fine-tunes only the noise parameter while keeping the base kernel frozen. This is 
    typically used after RFM training to build a GP with the learned metric for predictions.

    Supports three kernel types:
    - 'MahalanobisLaplace': Custom Mahalanobis-Laplace kernel with fixed M_
    - 'LaplaceSquared': Squared variant with fixed M_
    - 'Matern': Standard Matérn kernel (ν) with input transformation via sqrt(M_)

    Parameters
    ----------
    Xtr : torch.Tensor or np.ndarray
        Training inputs, shape (n, d).
    ytr : torch.Tensor or np.ndarray
        Training targets, shape (n,).
    M_ : torch.Tensor or np.ndarray
        Fixed metric matrix from RFM, shape (d, d). Must be positive definite.
    gamma_ : float
        Kernel scale parameter from RFM, used as is (must be positive; no clipping since 2026-12-16).
    var_ : float, default=1.0
        Initial signal variance (outputscale). Frozen during training.
    nu : float, default=1.5
        Smoothness parameter for Matern kernel (only used if kernel_type='Matern').
    no_noise : bool, default=False
        If True, fixes noise to 1e-4; otherwise learns noise.
    kernel_type : str, default='MahalanobisLaplace'
        Kernel type: 'MahalanobisLaplace', 'LaplaceSquared', or 'Matern'.
    trace_norm : bool, default=True
        For Mahalanobis kernels: if True, normalize trace(M_) = d.
    it : int, default=75
        Number of training iterations for noise optimization.
    matern_ls : str, default='one'
        Matern only: length-scale 1 (thesis, gamma_ not used) or 'gamma': sqrt(2 nu) / gamma_ (2026-12-15, the kernel
        whose gradient the RFM uses).

    Returns
    -------
    tuple : (model, likelihood)
        model : ExactGPModel_RFM
            Trained GP model (in eval mode, float32).
        likelihood : gpytorch.likelihoods.GaussianLikelihood
            Trained likelihood with optimized noise (in eval mode, float32).

    Notes
    -----
    - Works in float64 during training, converts to float32 for inference.
    - Automatically projects M_ to SPD if it has eigenvalues <= 1e-6.
    - Freezes base kernel parameters (gamma, M_) and outputscale during training.
    - Only optimizes noise parameter via Adam (lr=0.05) for 'it' iterations.
    - For Matern: ScaleKernel(MetricTransformKernel(Matern, M_)); length-scale 1 (matern_ls='one') or
      sqrt(2 nu) / gamma_ (matern_ls='gamma'). The metric is inside covar_module.
    - Clamps raw_outputscale and raw_noise to [-10, 10] during training for stability.
    - Moves all data to GPU if available.
    """

    # 2026-12-16: no clipping of gamma (before: capped at 20, and at [1e-2, 1e2] for Matern), so that the GP-RFM
    # uses the gamma of the RFM step; gamma is bounded where it is produced (ARD length-scale bounds, median heuristic).
    gamma_ = float(gamma_)
    if not (math.isfinite(gamma_) and gamma_ > 0):
        raise ValueError(f"gamma_ must be positive and finite, got {gamma_}")
    # check if M, gamma x and y are torch tensors   
    dtype  = torch.float64
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    Xtr = torch.as_tensor(Xtr, dtype=dtype, device=device)
    ytr = torch.as_tensor(ytr, dtype=dtype, device=device)
    M_  = torch.as_tensor(M_,  dtype=dtype, device=device)

    # check if M_ is spd
    M_eigvals = torch.linalg.eigvalsh(M_)
    if torch.any(M_eigvals <= 1e-6):
        M_ = project_to_spd(M_)

    likelihood = gpytorch.likelihoods.GaussianLikelihood(noise_constraint=gpytorch.constraints.GreaterThan(1e-4)).to(device=device, dtype=dtype)
    if kernel_type == 'Matern':
        # thesis interval [1e-3, 10]; widened only when var_ (e.g. the output scale of the ARD step, which is not bounded
        # by 10) lies outside it: setting it would otherwise raise. Every var_ that worked before gets the same interval.
        os_lo, os_hi = 1e-3, 10.0
        if not (os_lo < float(var_) < os_hi):
            os_lo, os_hi = min(os_lo, float(var_) / 10.0), max(os_hi, 10.0 * float(var_))
        outputscale_constraint = Interval(os_lo, os_hi)
        
        matern = gpytorch.kernels.MaternKernel(nu=nu)
        gamma_t = torch.tensor(gamma_, dtype=dtype, device=device) # compute lengthscale from gamma and nu
        ell = torch.sqrt(torch.tensor(2.0 * nu, dtype=dtype, device=device)) / gamma_t # lengthscale
        if matern_ls == 'gamma':
            matern.lengthscale = ell  # sqrt(2 nu) / gamma: (1 + gamma r) exp(-gamma r) for nu = 1.5
        elif matern_ls == 'one':
            matern.lengthscale = torch.tensor(1.0, dtype=dtype, device=device) # the metric is in sqrt(M_)
        else:
            raise ValueError(f"matern_ls={matern_ls!r}")
        # metric inside the kernel: ScaleKernel(MetricTransformKernel(Matern, M_)), so that copies of covar_module
        # (BoTorch SingleTaskGP in the BO scripts) use M_ (2026-12-16)
        kern = gpytorch.kernels.ScaleKernel(MetricTransformKernel(matern, M_),
                                            outputscale_constraint=outputscale_constraint)
        model = ExactGPModel_RFM(Xtr, ytr, likelihood, kern, kernel_type='Matern')
    elif kernel_type == 'MahalanobisLaplace':
        kern = MahalanobisLaplaceKernel(input_dim=Xtr.shape[1], full_metric=True, M_true=M_, trace_norm=trace_norm, squared=False)
        kern.raw_gamma.data = torch.tensor(softplus_inv(gamma_), dtype=dtype, device=device)
        model = ExactGPModel_RFM(Xtr, ytr, likelihood, kern, kernel_type='MahalanobisLaplace')

    elif kernel_type == 'LaplaceSquared':
        kern = MahalanobisLaplaceKernel(input_dim=Xtr.shape[1], full_metric=True, M_true=M_, trace_norm=trace_norm, squared=True)
        kern.raw_gamma.data = torch.tensor(softplus_inv(gamma_), dtype=dtype, device=device)
        model = ExactGPModel_RFM(Xtr, ytr, likelihood, kern, kernel_type='LaplaceSquared')

    model = model.to(device=device, dtype=dtype); likelihood = likelihood.to(device) 
    Xtr = Xtr.to(device)
    ytr = ytr.to(device)

    # set the outputscale to the provided value
    model.covar_module.outputscale = torch.tensor(var_, dtype=dtype, device=device)
    # ---- FREEZE only the RFM parameters (base kernel), NOT the outputscale
    for p in model.covar_module.base_kernel.parameters():
        p.requires_grad = False

    # mean and noise
    if no_noise:
        likelihood.noise = torch.tensor(1e-4, dtype=dtype)
        likelihood.raw_noise.requires_grad = False  # freeze noise

    # freeze the outputscale
    model.covar_module.raw_outputscale.requires_grad = False

    # train the noise too
    likelihood.raw_noise.requires_grad = True
    
    # optionally keep the mean bias learnable
    if hasattr(model, "mean_module") and hasattr(model.mean_module, "constant"):
        model.mean_module.constant.requires_grad = True

    model.train(); likelihood.train()
    mll = gpytorch.mlls.ExactMarginalLogLikelihood(likelihood, model) # marginal log likelihood
    # use Adam optimizer
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad] + 
                        [p for p in likelihood.parameters() if p.requires_grad], lr=0.05)
        
    for _ in range(it):
        model.train(); likelihood.train()
        opt.zero_grad()
        out  = model(Xtr)     # <-- forward pass
        loss = -mll(out, ytr)  # negative log marginal likelihood
        loss.backward()   # backpropagate
        opt.step()
        with torch.no_grad():
            # to avoid extreme values, clamp the lengthscale
            if hasattr(model.covar_module, "raw_outputscale"):
                model.covar_module.raw_outputscale.data.clamp_(-10.0, 10.0)  # clamp outputscale
            # also clamp noise
            if hasattr(likelihood, "raw_noise"):
                likelihood.raw_noise.data.clamp_(-10.0, 10.0)  # clamp noise

    # set the model to float32 and eval mode before returning
    model = model.to(dtype=torch.float32); likelihood = likelihood.to(dtype=torch.float32)
    model.eval(); likelihood.eval()

    return model, likelihood