import numpy as np
from utils import K_mah, kernel_alignment, gradient_wrt_X_kern
from scipy.spatial.distance import cdist
from tqdm import trange
import torch, gpytorch
from torch.nn.functional import softplus    
from gpytorch.constraints import Positive

class RFM:
    def __init__(self, X_train, y_train, T=10, norm_control=False, gamma=1.0, lam=1e-3, eps=1e-12, K_true=None, baseline=False, ARD=False):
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
        self.ARD = ARD

    def fit(self, X_val=None, y_val=None):
        
        self.M_rfm, self.alpha, self.list_align, self.list_rmse = train_rfm(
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
            ARD=self.ARD
        )
        return self.M_rfm, self.alpha, self.list_align, self.list_rmse


    def predict(self, X_t):
        # return self.alpha @ K_mah(X1=X_t, X2=self.X_train, M=self.M_rfm, gamma=self.gamma, var=1.0).T
        K_rfm = K_mah(X1=X_t, X2=self.X_train, M=self.M_rfm, gamma=self.gamma, var=1.0)
        y_rfm = K_rfm @ self.alpha
        # rmse_rfm = np.sqrt(np.mean((self.y_train - y_rfm)**2))
        return y_rfm

    # K_rfm = K_mah(X1=X_train, X2=X_train, M=M_rfm, gamma=gamma, var=1.0)
    # y_rfm = K_rfm @ alpha
    # rmse_rfm = np.sqrt(np.mean((y_train - y_rfm)**2))

    def rmse(self, X_, y_):
        y_pred = self.predict(X_)
        return np.sqrt(np.mean((y_ - y_pred)**2))


def train_rfm(T, X_train, y_train, K_true=None, gamma=1.0, eps=1e-12, lam=1e-3, X_val=None, y_val=None, norm_control=False, baseline=False, ARD=False):
    """
    Recursive Feature Machine (RFM) algorithm to learn the metric M and predict y.
    T: Number of iterations
    X: Input data of shape (n, d)
    y_true: True target values of shape (n,)
    gamma: Kernel parameter
    eps: Small constant for numerical stability
    lam: Regularization parameter
    Returns learned M, alpha, predicted y, and final kernel matrix K.
    """
    # Input X, y, Km, T
    # M initially identity matrix
    np.random.seed(0)
    n = X_train.shape[0]
    d = X_train.shape[1]
    m = y_train.shape[1] if len(y_train.shape) > 1 else 1
    M_rfm = np.eye(d) # initial M as identity matrix of size dxd

    list_align = []
    list_rmse = []

    # add the initial RMSE with initial M (identity matrix)
    K_init = K_mah(X1=X_train, X2=X_train, M=M_rfm, gamma=gamma, var=1.0)
    L_init = np.linalg.cholesky(K_init + lam*np.eye(n) + 1e-6*np.eye(n)) # add small jitter for numerical stability
    w_init = np.linalg.solve(L_init, y_train)
    alpha_init = np.linalg.solve(L_init.T, w_init) # shape (n,)
    y_init = K_init @ alpha_init
    rmse_init = np.sqrt(np.mean((y_train - y_init)**2))
    list_rmse.append(rmse_init)
    if K_true is not None:
        list_align.append(kernel_alignment(K_true, K_init))

    # if X_val is not None and y_val is not None:
    #     K_tetr = K_mah(X1=X_val, X2=X_train, M=M_rfm, gamma=gamma, var=1.0)
    #     y_rfm_test =  K_tetr @ alpha_init
    #     rmse_rfm_test = np.sqrt(np.mean((y_val - y_rfm_test)**2))
    #     # best_rmse = rmse_rfm_test

    if not baseline:
        # for t in range(T):
        for t in trange(T, desc="RFM Training"):
            K_m = K_mah(X1=X_train, X2=X_train, M=M_rfm, gamma=gamma, var=1.0)

            # Compute alpha
            L = np.linalg.cholesky(K_m + lam*np.eye(n) + 1e-6*np.eye(n)) # add small jitter for numerical stability
            w = np.linalg.solve(L, y_train)
            alpha = np.linalg.solve(L.T, w) # alpha = (K_m + lam*I)^-1 * y_train, shape (n,)            

            # Compute gradient and update M
            M_rfm = gradient_wrt_X_kern(X_train, alpha, M_rfm, gamma=gamma, eps=eps, norm_control=norm_control) 

            K_rfm = K_mah(X1=X_train, X2=X_train, M=M_rfm, gamma=gamma, var=1.0)
            y_rfm = K_rfm @ alpha
            rmse_rfm = np.sqrt(np.mean((y_train - y_rfm)**2))
             
            if X_val is not None and y_val is not None:
                K_tetr = K_mah(X1=X_val, X2=X_train, M=M_rfm, gamma=gamma, var=1.0)
                y_rfm_test = K_tetr @ alpha
                rmse_rfm_test = np.sqrt(np.mean((y_val - y_rfm_test)**2))

            if K_true is not None:
                list_align.append(kernel_alignment(K_true, K_m))
            list_rmse.append(rmse_rfm)

        if ARD:
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            torch.set_default_dtype(torch.float64)
            torch.manual_seed(0) # set the seed for reproducibility
            M_rfm, _, _ = train_gp_ARD(T=300, X_train=torch.tensor(X_train, dtype=torch.float32,device=device), y_train=torch.tensor(y_train, dtype=torch.float32,device=device), M_hat=M_rfm)
            K_rfm = K_mah(X1=X_train, X2=X_train, M=M_rfm, gamma=gamma, var=1.0)

        L = np.linalg.cholesky(K_rfm + lam*np.eye(n) + 1e-6*np.eye(n)) # add small jitter for numerical stability
        w = np.linalg.solve(L, y_train)
        alpha = np.linalg.solve(L.T, w) # shape (n,)
        print(f"Train RMSE: {rmse_rfm:.4f}")
        
    else:
        alpha = alpha_init
        M_rfm = np.eye(d)
    
    
    # print(f"Best Metric Matrix (M):\n{M_rfm}")

    return M_rfm, alpha, list_align, list_rmse


class MahalanobisLaplaceKernel_ARD(gpytorch.kernels.Kernel):
    is_stationary = True
    def __init__(self, input_dim):
        super().__init__()
        self.input_dim = input_dim
        # w > 0 così M = diag(w^2)
        self.register_parameter("raw_w", torch.nn.Parameter(torch.zeros(input_dim)))
        self.register_constraint("raw_w", Positive())

    @property
    def w(self):
        # learned lengthscales
        return self.raw_w_constraint.transform(self.raw_w)  # shape (d,)

    def forward(self, x1, x2, diag=False, **params):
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
        return torch.exp(-r)
    
    @torch.no_grad()
    def metric_matrix(self):
        w = self.w
        return torch.diag(w**2)    


class ExactGP(gpytorch.models.ExactGP):
    def __init__(self, x, y, likelihood, base_kernel):
        super().__init__(x, y, likelihood)
        self.mean_module  = gpytorch.means.ZeroMean() # zero mean
        self.covar_module = gpytorch.kernels.ScaleKernel(base_kernel) # defines kernel with learnable metric matrix M, initialize with full_metric=False so diagonal (ARD)
    
    def forward(self, x):
        return gpytorch.distributions.MultivariateNormal(
            self.mean_module(x), self.covar_module(x)
        )
    

def train_gp_ARD(T, X_train, y_train, X_test=None, y_test=None, M_hat=None):
    # make sure y_train is of shape (n,)
    if len(y_train.shape) > 1 and y_train.shape[1] == 1:
        y_train = y_train.flatten()
    if X_test is not None and y_test is not None and len(y_test.shape) > 1 and y_test.shape[1] == 1:
        y_test = y_test.flatten()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.set_default_dtype(torch.float64)

    # Rotate the data in order to change of basis according to M_hat
    evals, U = np.linalg.eigh(M_hat)
    evals = np.clip(evals, 0.0, None)
    # convert U to torch tensor
    U = torch.from_numpy(U).float()
    U = U.to(device)
    Z = X_train @ U


    likelihood = gpytorch.likelihoods.GaussianLikelihood().to(device)
    kernel = MahalanobisLaplaceKernel_ARD(input_dim=Z.shape[1]).to(device) # define kernel with learnable metric matrix M, initialize with full_metric=False so diagonal (ARD)
    with torch.no_grad():
        # inizializzo w0 = sqrt(v) = 1/ell0
        w0 = torch.from_numpy(np.sqrt(evals + 1e-8)).to(device, dtype=torch.float64)
        kernel.raw_w.copy_(kernel.raw_w_constraint.inverse_transform(w0))
    model = ExactGP(Z, y_train, likelihood, base_kernel=kernel).to(device)

    # training (marginal log-likelihood)
    model.train(); likelihood.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.05)

    mll = gpytorch.mlls.ExactMarginalLogLikelihood(likelihood, model)
    losses = []

    for _ in trange(T, desc="Training GP"):  # not needed to do many iterations since warm-start
        optimizer.zero_grad()
        out = model(Z)
        loss = -mll(out, y_train)  # negative log marginal likelihood
        loss.backward()
        optimizer.step()
        losses.append(loss.item())

        # add an early-stopping criterion based on the convergence of the loss function (optional)
        if _ > 25 and all(loss.item() >= l + 1e-6 for l in losses[-25:]):
            print("Early stopping")
            break

    # 
    model.eval(); likelihood.eval()
    with torch.no_grad(), gpytorch.settings.fast_pred_var():
        w_opt = model.covar_module.base_kernel.w.detach().cpu().numpy() # learned w

    # convert U to numpy again
    U = U.cpu().numpy()
    M_star  = U @ np.diag(w_opt**2) @ U.T   # SPD piena “afinata”

    return M_star, model, likelihood
