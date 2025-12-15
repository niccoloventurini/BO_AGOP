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
    if y <= 0:
        y = 1e-6
    if y > 20:
        y = 20.0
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
    def __init__(self, input_dim, full_metric=True, M_true=None, trace_norm=True, **kwargs):
        super().__init__()
        dtype = torch.float32
        self.input_dim = input_dim
        # uncomment these 2 lines if you want to learn gamma too
        raw = torch.tensor(softplus_inv(1.0), dtype=dtype) # initialize gamma to 1.0 (since there is a softplus transform)
        self.register_parameter("raw_gamma", torch.nn.Parameter(raw))
        self.register_constraint("raw_gamma", Positive())
        self.full_metric = full_metric
        self.trace_norm = trace_norm  # always normalize trace(M) = d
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
        return self.raw_gamma_constraint.transform(self.raw_gamma)

    def _L(self):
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
        
        if self.M_true is not None:
            # compute the Mahalanobis distance with the true M
            diff = x1.unsqueeze(-2) - x2.unsqueeze(-3)     # [n1, n2, d]
            M = self.M_true
            # compute (x1 - x2)^T M (x1 - x2) for all pairs
            dist = torch.sqrt(torch.einsum('...i,ij,...j->...', diff, M, diff) + 1e-12)  # add small epsilon for numerical stability
            return torch.exp(-self.gamma * dist)

        diff = x1t.unsqueeze(-2) - x2t.unsqueeze(-3)     # [n1, n2, d]
        dist = torch.linalg.vector_norm(diff, ord=2, dim=-1) # [n1, n2]
        return torch.exp(-self.gamma * dist)

class ExactGPModel(gpytorch.models.ExactGP):
    """Exact GP model with Mahalanobis Laplace Kernel."""
    def __init__(self, X, y, likelihood, base_kernel=None, kernel_type='MahalanobisLaplace',anisotropic=True):
        super().__init__(X, y, likelihood)
        self.mean_module = gpytorch.means.ZeroMean()
        # self.mean_module = gpytorch.means.ConstantMean()
        if kernel_type == 'Matern':
            if anisotropic:
                ard_lengths = X.shape[1]
            else:
                ard_lengths = None
            self.covar_module = gpytorch.kernels.ScaleKernel(gpytorch.kernels.MaternKernel(nu=1.5, ard_num_dims=ard_lengths))  # adds signal variance
            
            # sqrt_M = sqrtm_psd(M_)
        elif kernel_type == 'MahalanobisLaplace':
            self.covar_module = gpytorch.kernels.ScaleKernel(base_kernel)  # adds signal variance

    def forward(self, x):
        mean = self.mean_module(x)
        cov = self.covar_module(x)
        return gpytorch.distributions.MultivariateNormal(mean, cov)


# @njit(parallel=True, fastmath=True)
def train_gp(T, X_train, y_train, X_test=None, y_test=None, full_metric=False, M_true=None, kernel_type='MahalanobisLaplace', trace_norm=True, align_yy_bool=False, rmse_train_bool=False, anisotropic=True):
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
        - The function sets torch default dtype to float32.
        - It flattens targets of shape (n,1) to (n,).
        - Uses Adam optimizer and records an initial RMSE (train and optionally test) before training.
        - Implements simple early stopping (patience=30) and restores the best model state.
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
        kernel = MahalanobisLaplaceKernel(input_dim=X_train.shape[1], full_metric=full_metric, trace_norm=trace_norm) # define kernel with learnable metric matrix M
        model = ExactGPModel(X_train, y_train, likelihood, kernel)

    if kernel_type == 'Matern':
        model = ExactGPModel(X_train, y_train, likelihood, kernel_type='Matern', anisotropic=anisotropic)

    model.train(); likelihood.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01) # before 0.05
    # scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=10, threshold=1e-4, min_lr=1e-6, verbose=True)
    mll = gpytorch.mlls.ExactMarginalLogLikelihood(likelihood, model)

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
       
        pred_train = likelihood(model(X_train))  # or X_test
        mean_train = pred_train.mean
        rmse_train = torch.sqrt(torch.mean((y_train - mean_train)**2))
        list_rmse_train.append(rmse_train.item())

    if M_true is not None and kernel_type=='MahalanobisLaplace':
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
        optimizer.zero_grad()
        out = model(X_train)
        loss = -mll(out, y_train)   # negative log marginal likelihood
        loss.backward()
        optimizer.step()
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
    # K_rfm = torch.tensor(K_rfm_np, dtype=K_gp.dtype)
    K_gp_np = K_gp.cpu().numpy()
    # M_gp = model.covar_module.base_kernel.metric_matrix()

    if kernel_type=='MahalanobisLaplace':
        gamma = model.covar_module.base_kernel.gamma.detach().cpu().numpy().item()
        M_gp = model.covar_module.base_kernel.metric_matrix()
    else:
        gamma = None
        M_gp = None
        
    return model, likelihood, K_gp_np, list_loss, M_gp, gamma, list_rmse_train, list_rmse_test, list_align_yy, list_angles, list_angles_weighted



class ExactGPModel_RFM(gpytorch.models.ExactGP):
    """Exact GP model with Mahalanobis Laplace Kernel."""
    def __init__(self, X, y, likelihood, base_kernel, kernel_type='MahalanobisLaplace', M_=None):
        super().__init__(X, y, likelihood)
        self.mean_module = gpytorch.means.ZeroMean()
        # self.mean_module = gpytorch.means.ConstantMean()
        if kernel_type == 'Matern':
            # For Matern we expect a fully constructed ScaleKernel (passed as base_kernel)
            # Save sqrt_M for input transformation and assign the provided kernel as covar_module
            device = X.device if isinstance(X, torch.Tensor) else 'cuda' if torch.cuda.is_available() else 'cpu'
            sqrt_M = sqrtm_psd(M_)
            # self.sqrt_M = torch.tensor(sqrt_M, dtype=torch.float32, device=device)
            self.sqrt_M = sqrt_M.to(device=device, dtype=torch.float32)
            self.covar_module = base_kernel
            self.kernel_type = 'Matern'
        elif kernel_type == 'MahalanobisLaplace':
            # For the custom Laplace kernel we construct a ScaleKernel wrapping it
            self.covar_module = gpytorch.kernels.ScaleKernel(base_kernel)  # adds signal variance
            self.kernel_type = 'MahalanobisLaplace'
        self.base_kernel = base_kernel

    def forward(self, x):
        if self.kernel_type == 'Matern':
            # check if both have the same dtype and device
            device = x.device if isinstance(x, torch.Tensor) else 'cuda' if torch.cuda.is_available() else 'cpu'
            if self.sqrt_M.device != device or self.sqrt_M.dtype != x.dtype:
                self.sqrt_M = self.sqrt_M.to(device=device, dtype=x.dtype)

            x = x @ self.sqrt_M.T
            
        mean = self.mean_module(x)
        cov = self.covar_module(x)
        return gpytorch.distributions.MultivariateNormal(mean, cov)


def get_gpy_model(Xtr, ytr, M_, gamma_, var_=1.0, nu=1.5, no_noise=False, kernel_type='MahalanobisLaplace', trace_norm=True, it=75):    
    if gamma_ <= 1e-6:
        gamma_ = 1.0
    elif gamma_ >= 20:
        gamma_ = 20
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

    # likelihood = gpytorch.likelihoods.GaussianLikelihood()
    likelihood = gpytorch.likelihoods.GaussianLikelihood(noise_constraint=gpytorch.constraints.GreaterThan(1e-4)).to(device=device, dtype=dtype)
    # mean = gpytorch.means.ConstantMean()
    if kernel_type == 'Matern':
        outputscale_constraint = Interval(1e-3, 10.0)
        
        kern = gpytorch.kernels.ScaleKernel(gpytorch.kernels.MaternKernel(nu=nu),outputscale_constraint=outputscale_constraint)
        gamma_t = torch.tensor(gamma_, dtype=dtype, device=device)
        # Clamp gamma to avoid extreme lengthscales
        gamma_t = torch.clamp(gamma_t, min=1e-2, max=1e2)
        ell = torch.sqrt(torch.tensor(2.0 * nu, dtype=dtype, device=device)) / gamma_t
        kern.base_kernel.lengthscale = ell.to(device)
        model = ExactGPModel_RFM(Xtr, ytr, likelihood, kern, kernel_type='Matern', M_=M_)
    elif kernel_type == 'MahalanobisLaplace':
        kern = MahalanobisLaplaceKernel(input_dim=Xtr.shape[1], full_metric=True, M_true=M_, trace_norm=trace_norm)
        kern.raw_gamma.data = torch.tensor(softplus_inv(gamma_), dtype=dtype, device=device)
        model = ExactGPModel_RFM(Xtr, ytr, likelihood, kern, kernel_type='MahalanobisLaplace')

    # device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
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

    # keep the outputscale learnable
    # model.covar_module.raw_outputscale.requires_grad = True 
    # model.covar_module.outputscale = 1.0
    model.covar_module.raw_outputscale.requires_grad = False

    # train the noise too
    likelihood.raw_noise.requires_grad = True
    
    # optionally keep the mean bias learnable
    if hasattr(model, "mean_module") and hasattr(model.mean_module, "constant"):
        model.mean_module.constant.requires_grad = True

    model.train(); likelihood.train()
    mll = gpytorch.mlls.ExactMarginalLogLikelihood(likelihood, model)
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad] + 
                        [p for p in likelihood.parameters() if p.requires_grad], lr=0.05)
        
    
    # for _ in trange(it, desc="GP Training"):
    for _ in range(it):
        model.train(); likelihood.train()
        opt.zero_grad()
        # loss = -mll(model(model.train_inputs[0]), model.train_targets)  # NMLL train
        out  = model(Xtr)     # <-- forward pass
        loss = -mll(out, ytr)
        loss.backward()
        opt.step()
        with torch.no_grad():
            # to avoid extreme values, clamp the lengthscale
            if hasattr(model.covar_module, "raw_outputscale"):
                model.covar_module.raw_outputscale.data.clamp_(-10.0, 10.0)
            # also clamp noise
            if hasattr(likelihood, "raw_noise"):
                likelihood.raw_noise.data.clamp_(-10.0, 10.0)

    # set the model to float32 and eval mode before returning
    model = model.to(dtype=torch.float32); likelihood = likelihood.to(dtype=torch.float32)
    model.eval(); likelihood.eval()

    return model, likelihood
