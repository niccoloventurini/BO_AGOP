import numpy as np
from utils import K_mah, kernel_alignment, gradient_wrt_X_kern
from scipy.spatial.distance import cdist
from tqdm import trange
import torch, gpytorch
from torch.nn.functional import softplus    
from gpytorch.constraints import Positive, GreaterThan
import torch.nn.functional as F

class RFM:
    """
    Recursive Feature Machine (RFM)

    Learns a Mahalanobis metric M and Gaussian Process weights alpha to model
    regression targets y from inputs X. The algorithm alternates between
    solving for GP weights (alpha) given a kernel parameterized by M, and
    updating M via a gradient step that aims to improve predictive performance
    and (optionally) kernel alignment with a supplied reference kernel.
    Optionally refines the learned metric with a GP-ARD routine.

    Args:
        X_train (ndarray): Training inputs, shape (n, d).
        y_train (ndarray): Training targets, shape (n,) or (n, m).
        T (int, optional): Number of RFM iterations (default: 10).
        norm_control (bool, optional): If True, apply normalization control in
            the metric update routine.
        gamma (float, optional): Kernel bandwidth/lengthscale parameter. May be
            updated if ARD refinement is enabled.
        lam (float, optional): Ridge regularization added to kernel matrix
            before solving linear systems.
        eps (float, optional): Small constant used for numerical stability and
            SPD projection.
        K_true (ndarray, optional): Reference/full kernel matrix used to
            compute kernel alignment at each iteration.
        baseline (bool, optional): If True, skip metric learning and keep M = I.
        ARD (bool or tuple, optional): If True (or first element True when a
            tuple), perform automatic relevance determination (GP-ARD) after
            RFM iterations to refine M and gamma.
        X_full (ndarray, optional): Full input set corresponding to K_true for
            alignment computations.

    Attributes:
        M_rfm (ndarray): Learned d x d symmetric positive-definite Mahalanobis
            metric (trace-normalized so tr(M) = d).
        alpha (ndarray): Posterior GP weights used for prediction, shape (n,).
        list_align (list): Kernel alignment values per iteration (empty if K_true is None).
        list_rmse (list): RMSE values per iteration (initial RMSE included).
        ls (float): Initial/placeholder lengthscale used for ARD initialization
            (only relevant when ARD=True).

    Methods:
        fit(X_val=None, y_val=None):
            Train the RFM model and return (M_rfm, alpha, list_align, list_rmse, gamma).
        predict(X_t):
            Predict targets for new inputs X_t using the learned metric and alpha.
            Returns array of shape (n_test, m).
        rmse(X_, y_):
            Compute root-mean-square error on given dataset (X_, y_).

    Notes:
        - The metric M is enforced to be symmetric positive-definite (SPD) and
          is trace-normalized for identifiability.
        - Linear solves use Cholesky factorization with jitter and ridge
          (lam) to improve numerical stability.
        - When ARD is enabled, the code fits a small GP with a diagonal (ARD)
          Mahalanobis kernel to produce a refined full-metric M and possibly
          update the effective kernel parameter gamma.
    """
    
    def __init__(self, X_train, y_train, T=10, norm_control=False, gamma=1.0, lam=1e-3, eps=1e-12, K_true=None, baseline=False, ARD=False, X_full=None):
        """
        Recursive Feature Machine (RFM) class to learn the metric M and predict y.
        X_train: Input training data of shape (n, d)
        y_train: Input training labels of shape (n, m)
        T: Number of iterations
        norm_control: Whether to use normalization
        gamma: Kernel parameter
        """
        self.X_train = X_train
        self.y_train = y_train
        self.T = T
        self.norm_control = norm_control
        self.gamma = gamma
        self.lam = lam
        self.eps = eps
        self.K_true = K_true
        self.M_rfm = None
        self.alpha = None
        self.baseline = baseline
        self.list_align = []
        self.list_rmse = []
        # set seed for reproducibility
        np.random.seed(0)
        torch.manual_seed(0)
        self.ARD = bool(ARD)
        self.X_full = X_full
        self.ls = 1.0 # initial length-scale, only used if ARD=True

    def fit(self, X_val=None, y_val=None):
        """Train the RFM model."""

        self.M_rfm, self.alpha, self.list_align, self.list_rmse, self.gamma = train_rfm(
            T=self.T,
            X_train=self.X_train,
            y_train=self.y_train,
            K_true=self.K_true,
            gamma=self.gamma,
            eps=self.eps,
            lam=self.lam,
            X_val=X_val,
            y_val=y_val,
            norm_control=self.norm_control,
            baseline=self.baseline,
            ARD=self.ARD,
            X_full=self.X_full
        )
        return self.M_rfm, self.alpha, self.list_align, self.list_rmse, self.gamma


    def predict(self, X_t):
        """Predict y for new input data X_t using the learned RFM model."""
        # return self.alpha @ K_mah(X1=X_t, X2=self.X_train, M=self.M_rfm, gamma=self.gamma, var=1.0).T
        K_rfm = K_mah(X1=X_t, X2=self.X_train, M=self.M_rfm, gamma=self.gamma, var=1.0)
        y_rfm = K_rfm @ self.alpha
        #check eigenvalues of M_rfm
        eigvals = np.linalg.eigvalsh(self.M_rfm)
        # raise an assertion error if M_rfm is not SPD
        assert np.all(eigvals > 0), "M_rfm is not SPD"
        # raise an assertion error if y_rfm has NaN values
        assert not np.isnan(y_rfm).any(), "y_rfm has NaN values"
        return y_rfm

    # K_rfm = K_mah(X1=X_train, X2=X_train, M=M_rfm, gamma=gamma, var=1.0)
    # y_rfm = K_rfm @ alpha
    # rmse_rfm = np.sqrt(np.mean((y_train - y_rfm)**2))

    def rmse(self, X_, y_):
        y_pred = self.predict(X_)
        return np.sqrt(np.mean((y_ - y_pred)**2))

def project_to_spd(M, eps=None):
    """
    Project a symmetric matrix M to the nearest Symmetric Positive Definite (SPD) matrix.
    """
    # eigendecomp and clip eigenvalues
    w, U = np.linalg.eigh((M + M.T)/2)
    if eps is None:
        # default eps
        eps = 1e-8 * max(w.max(), 1.0)
    w_clipped = np.clip(w, eps, None)  # ensure eigenvalues >= eps
    
    return U @ np.diag(w_clipped) @ U.T


def train_rfm(T, X_train, y_train, K_true=None, gamma=1.0, eps=1e-12, lam=1e-3,
              X_val=None, y_val=None, norm_control=False, baseline=False, ARD=False, X_full=None):
    """Train Recursive Feature Machine (RFM) metric and GP weights.

    Learns a symmetric positive-definite Mahalanobis metric M and GP weights alpha
    by iteratively updating M (unless baseline=True). Optionally computes kernel
    alignment against K_true and can refine M with a GP-ARD routine.

    Args:
        T (int): number of RFM iterations.
        X_train (ndarray): (n, d) training inputs.
        y_train (ndarray): (n,) or (n,1) training targets.
        K_true (ndarray, optional): reference kernel for alignment.
        gamma (float): kernel lengthscale/bandwidth (may be updated by ARD).
        eps (float): small constant for stability/projection.
        lam (float): ridge regularization for kernel solves.
        X_val, y_val (ndarray, optional): validation set for optional RMSE checks.
        norm_control (bool): passed to gradient update routine.
        baseline (bool): if True, skip metric learning and return M=I alpha.
        ARD (bool or tuple): if True, refine M via train_gp_ARD.
        X_full (ndarray, optional): full input set corresponding to K_true.

    Returns:
        M_rfm (ndarray): learned (d,d) SPD metric (trace-normalized).
        alpha (ndarray): posterior weights (n,).
        list_align (list): alignment values per iteration (empty if K_true is None).
        list_rmse (list): RMSE values per iteration (initial RMSE included).
        gamma (float): final kernel parameter (may change if ARD used).
    """
    # Input X, y, Km, T
    # M initially identity matrix
    np.random.seed(0)
    n = X_train.shape[0]
    d = X_train.shape[1]
    m = y_train.shape[1] if len(y_train.shape) > 1 else 1
    M_rfm = np.eye(d) # initial M as identity matrix of size dxd
    I_n = np.eye(n)

    list_align = []
    list_rmse = []

    # add the initial RMSE with initial M (identity matrix)
    K_init = K_mah(X1=X_train, X2=X_train, M=M_rfm, gamma=gamma, var=1.0)
    L_init = np.linalg.cholesky(K_init + lam*I_n + 1e-6*I_n) # add small jitter for numerical stability
    w_init = np.linalg.solve(L_init, y_train)
    alpha_init = np.linalg.solve(L_init.T, w_init) # shape (n,)
    y_init = K_init @ alpha_init
    rmse_init = np.sqrt(np.mean((y_train - y_init)**2))
    list_rmse.append(rmse_init)
    if K_true is not None:
        K_init_full = K_mah(X1=X_full, X2=X_full, M=M_rfm, gamma=gamma, var=1.0)
        list_align.append(kernel_alignment(K_true, K_init_full))

    if not baseline:
        # for t in range(T):
        for t in trange(T, desc="RFM Training"):
            K_m = K_mah(X1=X_train, X2=X_train, M=M_rfm, gamma=gamma, var=1.0)

            # Compute alpha
            L = np.linalg.cholesky(K_m + lam*I_n + 1e-6*I_n) # add small jitter for numerical stability
            w = np.linalg.solve(L, y_train)
            alpha = np.linalg.solve(L.T, w) # alpha = (K_m + lam*I)^-1 * y_train, shape (n,)            

            # Compute gradient and update M
            M_rfm = gradient_wrt_X_kern(X_train, alpha, M_rfm, gamma=gamma, eps=eps, norm_control=norm_control) 
            M_rfm = np.array(M_rfm, dtype=np.float64)
            M_rfm = (M_rfm + M_rfm.T) / 2            
            # ensure M is SPD
            eigs = np.linalg.eigvalsh(M_rfm)
            
            if np.min(eigs) <= 0:
                M_rfm = project_to_spd(M_rfm, eps=1e-3)
                # ensure symmetry
                M_rfm = (M_rfm + M_rfm.T) / 2

            # normalize the trace of M to be d (dimensionality)
            trace = np.trace(M_rfm)
            M_rfm = (d / trace) * M_rfm

            M_rfm += 1e-12 * np.trace(M_rfm)/d * np.eye(d) # add small jitter to the diagonal to ensure SPD
            M_rfm = 0.5*(M_rfm + M_rfm.T)

            K_rfm = K_mah(X1=X_train, X2=X_train, M=M_rfm, gamma=gamma, var=1.0)
            y_rfm = K_rfm @ alpha
            rmse_rfm = np.sqrt(np.mean((y_train - y_rfm)**2))
             
            if X_val is not None and y_val is not None:
                K_tetr = K_mah(X1=X_val, X2=X_train, M=M_rfm, gamma=gamma, var=1.0)
                y_rfm_test = K_tetr @ alpha
                rmse_rfm_test = np.sqrt(np.mean((y_val - y_rfm_test)**2))

            if K_true is not None:
                K_full = K_mah(X1=X_full, X2=X_full, M=M_rfm, gamma=gamma, var=1.0)
                list_align.append(kernel_alignment(K_true, K_full))
                # print(f"Iteration {t+1}/{T}, Alignment: {list_align[-1]:.4f}")
            list_rmse.append(rmse_rfm)

        # can happen that ARD is a tuple, in case take the first element
        if isinstance(ARD, tuple):
            ARD = ARD[0]
        if ARD:
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            torch.set_default_dtype(torch.float64)
            torch.manual_seed(0) # set the seed for reproducibility
            M_rfm, _, _, gamma = train_gp_ARD(T=500, X_train=torch.tensor(X_train, dtype=torch.float64,device=device), y_train=torch.tensor(y_train, dtype=torch.float64,device=device), M_hat=M_rfm)
            eigs, _ = np.linalg.eigh(M_rfm)
            if np.min(eigs) < 0:
                M_rfm = project_to_spd(M_rfm, eps=1e-6)
                # ensure symmetry
                M_rfm = (M_rfm + M_rfm.T) / 2
            K_rfm = K_mah(X1=X_train, X2=X_train, M=M_rfm, gamma=gamma, var=1.0)

        L = np.linalg.cholesky(K_rfm + lam*I_n + 1e-6*I_n) # add small jitter for numerical stability
        w = np.linalg.solve(L, y_train)
        alpha = np.linalg.solve(L.T, w) # shape (n,)
        print(f"Train RMSE: {rmse_rfm:.4f}")
        
    else:
        alpha = alpha_init
        M_rfm = np.eye(d)
    
    
    # print(f"Best Metric Matrix (M):\n{M_rfm}")

    return M_rfm, alpha, list_align, list_rmse, gamma


class MahalanobisLaplaceKernel_ARD(gpytorch.kernels.Kernel):
    """
    Mahalanobis Laplace Kernel with Automatic Relevance Determination (ARD).
    K(x, y) = exp(-||x - y||_M / ls), where ||x - y||_M = sqrt((x - y)^T M (x - y))
    where M = diag(w^2) is a diagonal metric matrix with learnable parameters w.
    The length-scale ls is also learnable.
    Inputs:
    - input_dim: Dimensionality of the input data.
    Outputs:
    - Kernel function that can be used in GPyTorch models.
    """
    is_stationary = True
    def __init__(self, input_dim):
        super().__init__()
        self.input_dim = input_dim
        # w > 0 so M = diag(w^2)
        self.register_parameter("raw_w", torch.nn.Parameter(torch.zeros(input_dim)))
        self.register_constraint("raw_w", Positive())
        # initialize ls
        self.register_parameter("raw_ls", torch.nn.Parameter(torch.tensor(0.0, dtype=torch.float64)))
        self.register_constraint("raw_ls", Positive())

    @property
    def w(self):
        """
        Returns the scaled w parameters ensuring ||w||^2 = d.
        """
        # retrieve w and set a constraint: ||w||^2 = d  => tr(M)=d
        w = self.raw_w_constraint.transform(self.raw_w)
        w = (self.input_dim / (torch.sum(w**2) + 1e-6))**0.5 * w
        return w  
    
    @property
    def ls(self):
        """
        Returns the length-scale parameter.
        """
        return self.raw_ls_constraint.transform(self.raw_ls)

    def forward(self, x1, x2, diag=False, **params):
        """
        Compute the Mahalanobis Laplace kernel between x1 and x2.
        """
        # scale inputs by w for each dimension (ARD)
        # ensure to be in the same device as x1, x2
        x1 = x1.to(self.w.device)
        x2 = x2.to(self.w.device)
        x1s = x1 * self.w
        x2s = x2 * self.w
        if diag:
            return x1s.new_ones(x1s.shape[-2])   # return 1 on the diagonal 
        # compute pairwise L2 distances
        diff = x1s.unsqueeze(-2) - x2s.unsqueeze(-3)    # [n1, n2, d]
        r = torch.linalg.vector_norm(diff, dim=-1)      # [n1, n2], norm L2 
        return torch.exp(-r / self.ls)  # Laplace kernel: exp(-||x-y||_2 / ls)
    
    @torch.no_grad()
    def metric_matrix(self):
        return torch.diag(self.w**2) #Since we initialize w = sqrt(v) = 1/ell, and also in the forward we scale by w, the metric matrix is M = diag(w^2)


class ExactGP(gpytorch.models.ExactGP):
    """Exact GP model with Mahalanobis Laplace Kernel and ARD."""
    def __init__(self, x, y, likelihood, base_kernel):
        super().__init__(x, y, likelihood)
        self.mean_module  = gpytorch.means.ZeroMean() # zero mean
        self.covar_module = gpytorch.kernels.ScaleKernel(base_kernel) # defines kernel with learnable metric matrix M, initialize with full_metric=False so diagonal (ARD)
    
    def forward(self, x):
        return gpytorch.distributions.MultivariateNormal(
            self.mean_module(x), self.covar_module(x)
        )
    

def train_gp_ARD(T, X_train, y_train, X_test=None, y_test=None, M_hat=None):
    """
    Train a Gaussian Process with Mahalanobis Laplace Kernel and Automatic Relevance Determination (ARD).

    This block performs lightweight input validation and prepares numeric types for the downstream
    GP training routine.

    Args:
        T (int): Number of training iterations (must be > 0).
        X_train (array-like): Training inputs of shape (n, d).
        y_train (array-like): Training targets of shape (n,) or (n, 1).
        X_test (array-like, optional): Test inputs (m, d).
        y_test (array-like, optional): Test targets (m,) or (m, 1).
        M_hat (array-like): Initial Mahalanobis metric (d, d). Will be symmetrized and projected
                            to be positive semidefinite if necessary.

    Returns:
        M_star, model, likelihood, gamma_ard  (see function return later).
    """
    # make sure y_train is of shape (n,)
    if len(y_train.shape) > 1 and y_train.shape[1] == 1:
        y_train = y_train.flatten()
    if X_test is not None and y_test is not None and len(y_test.shape) > 1 and y_test.shape[1] == 1:
        y_test = y_test.flatten()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.set_default_dtype(torch.float64)

    patience = 30 # patience for early stopping
    best_loss = float('inf')
    wait = 0

    # Rotate the data in order to change of basis according to M_hat
    evals, U = np.linalg.eigh(M_hat)
    evals = np.clip(evals, 0.0, None)
    # convert U to torch tensor
    U = torch.from_numpy(U).float()
    U = U.to(device)
    U = U.type(torch.float64)
    Z = X_train @ U


    likelihood = gpytorch.likelihoods.GaussianLikelihood().to(device)
    kernel = MahalanobisLaplaceKernel_ARD(input_dim=Z.shape[1]).to(device) # define kernel with learnable metric matrix M, initialize with full_metric=False so diagonal (ARD)
    with torch.no_grad():
        # initialize  w0 = sqrt(v) = 1/ell0
        w0 = torch.from_numpy(np.sqrt(evals + 1e-8)).to(device, dtype=torch.float64)  # add small value to avoid zero
        kernel.raw_w.copy_(kernel.raw_w_constraint.inverse_transform(w0)) # initialize w
        
        # median heuristic per ls
        Zs = Z * kernel.w            # apply ARD init
        r  = torch.cdist(Zs, Zs, p=2)
        iu = torch.triu_indices(r.size(0), r.size(1), offset=1, device=r.device) # upper triangular indices without diagonal to have pairwise distances
        r_ut = r[iu[0], iu[1]]
        ls0 = torch.median(r_ut[r_ut > 0]) # median of non-zero distances
        kernel.raw_ls.copy_(kernel.raw_ls_constraint.inverse_transform(ls0))
    
    model = ExactGP(Z, y_train, likelihood, base_kernel=kernel).to(device)

    # training (marginal log-likelihood)
    model.train(); likelihood.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    # scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=10, threshold=1e-4, min_lr=1e-6, verbose=True)

    mll = gpytorch.mlls.ExactMarginalLogLikelihood(likelihood, model)
    losses = []

    for _ in trange(T, desc="Training GP"):  # not needed to do many iterations since warm-start
        optimizer.zero_grad()
        out = model(Z)
        loss = -mll(out, y_train)  # negative log marginal likelihood
        loss.backward()
        optimizer.step()
        # scheduler.step(loss)
        losses.append(loss.item())

        if loss.item() < best_loss - 1e-6:  # a small threshold to avoid stopping too early
            best_loss = loss.item()
            wait = 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= patience:
                print(f"Early stopping at iteration {_+1}")
                if 'best_state' in locals():
                    model.load_state_dict(best_state, strict=True)
                break

    
    model.eval(); likelihood.eval()
    with torch.no_grad(), gpytorch.settings.fast_pred_var():
        w_opt = model.covar_module.base_kernel.w.detach().cpu().numpy() # learned w

    gamma_ard = 1.0 / model.covar_module.base_kernel.ls.detach().cpu().numpy().item()

    # convert U to numpy again
    U = U.cpu().numpy()
    M_star  = U @ np.diag(w_opt**2) @ U.T   # SPD matrix M = U * diag(w^2) * U^T
    # print eigenvalues of M_star
    eigs = np.linalg.eigvalsh(M_star)
    return M_star, model, likelihood, gamma_ard
