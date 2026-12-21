import numpy as np
from scipy.spatial.distance import cdist
from tqdm import trange
import torch, gpytorch   
from gpytorch.constraints import Positive, Interval
from scipy.optimize import linear_sum_assignment
from .k_matern import K_matern
from .synt_data import K_mah, mahalanobis_cdist
from .kernel_alignment import kernel_alignment_yy_centered, kernel_alignment

def gradient_wrt_X_kern(X, alpha, M_, gamma=1.0, eps=1e-12, K_train=None, norm_control=False, kernel_type='MahalanobisLaplace',ytr=None, nu=1.5, matern_ls='one'):
    """
    Compute d/dX of f(X) = sum_i alpha[i] * K_M(X[i], X[j]) for all j (Mahalanobis kernel).
    Returns the AGOP G^T G / n of the gradients G (n, d).

    Exact gradients of the kernels used in train_rfm (2026-12-16):
      Laplace         -gamma exp(-gamma r) / r M (x - z)
      LaplaceSquared  -2 gamma exp(-gamma r^2) M (x - z)   (before: factor 2 gamma missing; direction unchanged)
      Matern          K_matern has length-scale 1 (matern_ls='one', gamma not used): g = sqrt(2 nu);
                      matern_ls='gamma' (length-scale sqrt(2 nu) / gamma, torch version only): g = gamma.
                      Before, g = gamma always: the gradient of a different kernel than K_matern (OpenML bug 7).
    """
    M_ = 0.5 * (M_ + M_.T) # ensure symmetry

    r = mahalanobis_cdist(X, X, M_)
    # r = np.maximum(r, eps)  # Avoid division by zero

    r = np.where(r < 1e-4, np.zeros(1, dtype=np.float64), r) # avoid division by zero
    # r = np.where(r < 1e-10, 0, r) # avoid division by zero

    # K_train = K_mah(X, M_, gamma=gamma, var=1.0)
    if K_train is None:
        z = X.copy()
        if kernel_type == 'MahalanobisLaplace':
            K_train = K_mah(X1=X, X2=z, M=M_, gamma=gamma, var=1.0, squared=False)
        elif kernel_type == 'LaplaceSquared':
            K_train = K_mah(X1=X, X2=z, M=M_, gamma=gamma, var=1.0, squared=True)
        elif kernel_type == 'Matern':
            K_train = K_matern(X1=X, X2=z, M_=M_, gamma_=gamma, var_=1.0, numpy_out=True,nu=nu)


    # eps = 1e-6
    # r_tilde = np.sqrt(r * r + eps * eps)  # add small value to zero distances to avoid division by zero 
    # r = cdist(X, X, metric='mahalanobis', VI=M_)
    if kernel_type == 'MahalanobisLaplace':
        with np.errstate(divide='ignore'): # ignore division by zero warnings
            K_grad = K_train / r  # shape (n,n), elementwise division
        K_grad[K_grad == float("inf")] = 0.0 # replace inf with 0
        K_grad[K_grad == float("-inf")] = 0.0 # replace -inf with 0
        # np.fill_diagonal(K_grad, 0.0)
    elif kernel_type == 'LaplaceSquared':
        K_grad = K_train  # if the kernel is the squared Laplace, don't divide by r
    elif kernel_type == 'Matern':
        # --- Correct K_grad for Matern: K_grad = (1/r) * d k(r)/dr ---
        # We assume the mapping used in your K_matern:
        # ell = sqrt(2*nu) / gamma  ==> for nu=1.5: k(r)=var*(1+gamma*r)*exp(-gamma*r)
        #                           ==> for nu=2.5: k(r)=var*(1+gamma*r+(gamma*r)^2/3)*exp(-gamma*r)
        if matern_ls == 'one':
            g = np.sqrt(2.0 * nu)  # K_matern: length-scale 1, (1 + sqrt3 r) exp(-sqrt3 r) for nu = 1.5
        elif matern_ls == 'gamma':
            g = gamma
        else:
            raise ValueError(f"matern_ls={matern_ls!r}")
        t = g * r
        exp_term = np.exp(-t)

        # IMPORTANT: var_ (outputscale) must match the one used in K_matern
        # If you always use var_=1.0 in K_matern, keep var_=1.0 here as well.
        var_ = 1.0  # <-- set this to the same var_ used in K_matern if different

        if nu == 1.5:
            # (1/r) dk/dr = -var * g^2 * exp(-g r)
            K_grad = -(var_ * (g ** 2)) * exp_term
        elif nu == 2.5:
            # (1/r) dk/dr = -var * (g^2/3) * (1 + g r) * exp(-g r)
            K_grad = -(var_ * (g ** 2) / 3.0) * (1.0 + t) * exp_term
        else:
            raise ValueError("Only nu=1.5 or nu=2.5 supported for analytic Matern gradient.")

        # Set diagonal / zero-distance entries to 0 (gradient is 0 there)
        K_grad = np.where(r < 1e-12, 0.0, K_grad)

    XM = X @ M_  # shape (n,d)

    A = alpha[None, :] * K_grad      # shape (n, n)
    aKX = A @ XM                     # shape (n, d)
    coeff = A.sum(axis=1)            # shape (n,)
    aKz = coeff[:, None] * XM  # shape (n,d)
    if kernel_type == 'MahalanobisLaplace':
        G = (aKX - aKz) * (-gamma)  # shape (n,d)
    elif kernel_type == 'LaplaceSquared':
        G = (aKX - aKz) * (-2.0 * gamma)  # d/dx exp(-gamma r^2) = -2 gamma exp(-gamma r^2) M (x - z)
    elif kernel_type == 'Matern':
        G = (aKX - aKz)  # shape (n,d); factor -g^2 already in K_grad

    if norm_control:
        G = rsvd_norm_control(G, keep_p=0.5)

    M = G.T @ G / len(G)  # shape (d, d) 
    
    return M

def rsvd_norm_control(J, keep_p=0.5):
    """
    Perform rank-k approximation of J using randomized SVD, keeping the top keep_p proportion of singular values.
    """
    k = int(keep_p * J.shape[1])
    u, s, v = np.linalg.svd(J, full_matrices=False)
    return np.dot(u[:, :k], np.dot(np.diag(s[:k]), v[:k, :]))


class RFM:
    """
    Recursive Feature Machine (RFM)

    Learns a Mahalanobis metric M and GP weights alpha by alternating between solving
    for alpha given kernel K(M) and updating M via gradient steps. Optionally refines
    M with GP-ARD.

    Args:
        X_train (ndarray): Training inputs (n, d).
        y_train (ndarray): Training targets (n,) or (n, m).
        T (int): Number of RFM iterations (default: 10).
        norm_control (bool): Apply normalization control in metric updates (default: False).
        gamma (float): Kernel bandwidth/lengthscale (default: 1.0, updated if ARD=True).
        lam (float): Ridge regularization for kernel solves (default: 1e-3).
        eps (float): Numerical stability constant for SPD projection (default: 1e-12).
        K_true (ndarray, optional): Reference kernel for alignment computation.
        baseline (bool): If True, skip learning and use M=I (default: False).
        ard_iters, ard_lr, ard_ls_bounds, ard_kernel: passed to train_gp_ARD (thesis: 100, 0.001, (0.05, 5), 'laplace'; also 'squared', 'matern').
        ARD (bool or tuple): If True, refine M via GP-ARD after iterations (default: False).
        X_full (ndarray, optional): Full inputs corresponding to K_true.
        alignf (bool, optional): Compute alignment-based kernel weighting (default: None).
        y_train_full (ndarray, optional): Full targets for alignf computation.
        each_iter (bool): Apply ARD at each iteration if True (default: True).
        M_true (ndarray, optional): Ground-truth metric for eigenvector alignment.
        kernel_type (str): 'MahalanobisLaplace', 'LaplaceSquared', or 'Matern' (default: 'MahalanobisLaplace').
        isotropic (bool): Use isotropic metric if True (default: False).

    Attributes:
        M_rfm (ndarray): Learned SPD metric (d, d), trace-normalized: tr(M)=d.
        alpha (ndarray): GP weights for prediction (n,).
        K_rfm (ndarray): Final kernel matrix (n, n).
        list_align (list): Kernel alignment values per iteration.
        list_align_yy (list): Alignment with target kernel yy^T per iteration.
        list_rmse (list): Training RMSE per iteration (includes initial).
        rmse_rfm_test (float): Final test RMSE if X_val provided.
        list_angles (list): Average eigenvector alignment with M_true per iteration.
        list_angles_weighted (list): Weighted eigenvector alignment per iteration.
        output_scale (float): Learned kernel output scale.

    Methods:
        fit(X_val=None, y_val=None, trace_norm=True):
            Train RFM. Returns (M_rfm, alpha, list_align, list_rmse, gamma, K_rfm,
            list_align_yy, rmse_rfm_test, list_angles, list_angles_weighted).
        predict(X_t):
            Predict on new inputs X_t using learned metric. Returns (n_test, m).
        rmse(X_, y_):
            Compute RMSE on dataset (X_, y_).

    Notes:
        - M enforced SPD via eigendecomposition clipping and trace-normalized for identifiability.
        - Cholesky solves with jitter (lam + 1e-4*I) for stability.
        - ARD fits diagonal Mahalanobis kernel to refine M and gamma.
    """
    
    def __init__(
            self, X_train, y_train, T=10, norm_control=False, gamma=1.0, lam=1e-3, eps=1e-12, K_true=None, baseline=False, ARD=False, X_full=None, alignf=None, y_train_full=None, each_iter=True, M_true=None, kernel_type='MahalanobisLaplace', isotropic=False,
            ard_iters=100, ard_lr=0.001, ard_ls_bounds=(0.05, 5.0), ard_kernel='laplace'
            ):
        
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
        np.random.seed(0)
        torch.manual_seed(0)
        self.ARD = bool(ARD)
        self.X_full = X_full
        self.ls = 1.0 # initial length-scale, only used if ARD=True
        self.y_train_full = y_train_full
        self.alignf=alignf
        self.K_rfm = None
        self.list_align_yy = []
        self.rmse_rfm_test = None
        self.each_iter = each_iter
        self.M_true = M_true
        self.isotropic = isotropic
        self.list_angles = []
        self.list_angles_weighted = []
        self.kernel_type = kernel_type
        if self.kernel_type not in ['MahalanobisLaplace', 'Matern', 'LaplaceSquared']:
            raise ValueError("kernel_type must be 'MahalanobisLaplace', 'Matern', or 'LaplaceSquared'")
        self.output_scale = 1.0
        self.ard_iters, self.ard_lr, self.ard_ls_bounds = ard_iters, ard_lr, ard_ls_bounds  # thesis defaults
        self.ard_kernel = ard_kernel  # 'laplace' (thesis), 'squared' or 'matern'

    def fit(self, X_val=None, y_val=None, trace_norm=True):
        """
        Train RFM model.
    
        Args:
            X_val (ndarray, optional): Validation inputs (m, d).
            y_val (ndarray, optional): Validation targets (m,).
            trace_norm (bool): Normalize tr(M)=d if True (default: True).
        
        Returns:
            tuple: (M_rfm, alpha, list_align, list_rmse, gamma, K_rfm, 
                    list_align_yy, rmse_rfm_test, list_angles, list_angles_weighted).
        """

        self.M_rfm, self.alpha, self.list_align, self.list_rmse, self.gamma, self.K_rfm, self.list_align_yy, self.rmse_rfm_test, self.list_angles, self.list_angles_weighted, self.output_scale = train_rfm(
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
            X_full=self.X_full,
            alignf=self.alignf,
            y_train_full=self.y_train_full,
            each_iter=self.each_iter,
            M_true=self.M_true,
            kernel_type=self.kernel_type,
            trace_norm=trace_norm,
            isotropic=self.isotropic,
            ard_iters=self.ard_iters,
            ard_lr=self.ard_lr,
            ard_ls_bounds=self.ard_ls_bounds,
            ard_kernel=self.ard_kernel
        )
        return self.M_rfm, self.alpha, self.list_align, self.list_rmse, self.gamma, self.K_rfm, self.list_align_yy, self.rmse_rfm_test, self.list_angles, self.list_angles_weighted


    def predict(self, X_t):
        """
        Predict targets for new inputs using learned RFM metric.
    
        Args:
            X_t (ndarray): Test inputs (n_test, d).
        
        Returns:
            ndarray: Predicted targets (n_test,) or (n_test, m).
        """
        if self.kernel_type == 'MahalanobisLaplace':
            K_rfm = K_mah(X1=X_t, X2=self.X_train, M=self.M_rfm, gamma=self.gamma, var=1.0, squared=False)
        elif self.kernel_type == 'LaplaceSquared':
            K_rfm = K_mah(X1=X_t, X2=self.X_train, M=self.M_rfm, gamma=self.gamma, var=1.0, squared=True)
        elif self.kernel_type == 'Matern':
            K_rfm = K_matern(X1=X_t, X2=self.X_train, M_=self.M_rfm, gamma_=self.gamma, var_=1.0, numpy_out=True)
        y_rfm = K_rfm @ self.alpha
        #check eigenvalues of M_rfm
        eigvals = np.linalg.eigvalsh(self.M_rfm)
        # raise an assertion error if M_rfm is not SPD
        assert np.all(eigvals > 0), "M_rfm is not SPD"
        # raise an assertion error if y_rfm has NaN values
        assert not np.isnan(y_rfm).any(), "y_rfm has NaN values"
        return y_rfm

    def rmse(self, X_, y_):
        """
        Compute RMSE on dataset (X_, y_).
        """
        y_pred = self.predict(X_)
        return np.sqrt(np.mean((y_ - y_pred)**2))

def project_to_spd(M, eps=None):
    """
    Project a symmetric matrix M to the nearest Symmetric Positive Definite (SPD) matrix.
    
    Args:
        M (ndarray): Input symmetric matrix (d, d).
        eps (float, optional): Minimum eigenvalue threshold for SPD projection. If None, defaults to 1e-6 * max(eigenvalue_max, 1.0).
    returns:
        ndarray: Projected SPD matrix (d, d).
    """
    # eigendecomp and clip eigenvalues
    # set it to double for numerical stability, then if needed convert back to original dtype
    original_dtype = M.dtype
    M = M.astype(np.float64)
    w, U = np.linalg.eigh((M + M.T)/2)
    if eps is None:
        # default eps
        eps = 1e-6 * max(w.max(), 1.0)
    w_clipped = np.clip(w, eps, None)  # ensure eigenvalues >= eps
    M_hat = U @ np.diag(w_clipped) @ U.T
    return M_hat.astype(original_dtype)


def train_rfm(T, X_train, y_train, K_true=None, gamma=1.0, eps=1e-12, lam=1e-3,
              X_val=None, y_val=None, norm_control=False, baseline=False, ARD=False, X_full=None, alignf=False, X_train_full=None ,y_train_full=None, each_iter=True, M_true=None, kernel_type='MahalanobisLaplace', trace_norm=True, isotropic=False,
              ard_iters=100, ard_lr=0.001, ard_ls_bounds=(0.05, 5.0), ard_kernel='laplace'):
    """Train RFM metric and GP weights.

    Learns SPD Mahalanobis metric M and GP weights alpha by iteratively updating M
    via gradient steps (unless baseline=True). Optionally refines M with GP-ARD.

    Args:
        T (int): Number of RFM iterations.
        X_train (ndarray): Training inputs (n, d).
        y_train (ndarray): Training targets (n,) or (n, 1).
        K_true (ndarray, optional): Reference kernel for alignment computation.
        gamma (float): Kernel bandwidth/lengthscale (default: 1.0, updated by ARD).
        eps (float): Stability constant for SPD projection (default: 1e-12).
        lam (float): Ridge regularization for kernel solves (default: 1e-3).
        X_val, y_val (ndarray, optional): Validation set for RMSE tracking.
        norm_control (bool): Apply normalization in gradient updates (default: False).
        baseline (bool): If True, skip learning and use M=I (default: False).
        ARD (bool or tuple): If True, refine M via GP-ARD (default: False).
        X_full (ndarray, optional): Full input set for K_true alignment.
        alignf (bool): Compute alignment-based kernel weighting (default: False).
        X_train_full (ndarray, optional): Full training inputs for alignf.
        y_train_full (ndarray, optional): Full training targets for alignf.
        each_iter (bool): Apply ARD at each iteration if True (default: True).
        M_true (ndarray, optional): Ground-truth metric for eigenvector alignment.
        kernel_type (str): 'MahalanobisLaplace', 'LaplaceSquared', or 'Matern' (default: 'MahalanobisLaplace').
        trace_norm (bool): Normalize tr(M)=d if True (default: True).
        isotropic (bool): Use isotropic metric if True (default: False).

    Returns:
        tuple: (M_rfm, alpha, list_align, list_rmse, gamma, K_rfm, list_align_yy,
                list_rmse_rfm_test, list_angles, list_angles_weighted, output_scale).
            - M_rfm: Learned SPD metric (d, d), trace-normalized.
            - alpha: Posterior GP weights (n,).
            - list_align: Kernel alignment with K_true per iteration.
            - list_rmse: Training RMSE per iteration (includes initial).
            - gamma: Final kernel parameter.
            - K_rfm: Final kernel matrix (n, n).
            - list_align_yy: Alignment with yy^T per iteration.
            - list_rmse_rfm_test: Validation RMSE per iteration (None if no validation).
            - list_angles: Average eigenvector alignment with M_true per iteration.
            - list_angles_weighted: Weighted eigenvector alignment per iteration.
            - output_scale: Learned kernel output scale.
    """
    # Input X, y, Km, T
    # M initially identity matrix
    np.random.seed(0)
    n = X_train.shape[0]
    d = X_train.shape[1]
    m = y_train.shape[1] if len(y_train.shape) > 1 else 1
    M_rfm = np.eye(d) # initial M as identity matrix of size dxd
    I_n = np.eye(n)
    output_scale = 1.0

    list_align = []
    list_align_yy = []
    list_rmse = []
    list_rmse_rfm_test = []
    list_angles = []
    list_angles_weighted = []

    # add the initial RMSE with initial M (identity matrix)
    if kernel_type == 'MahalanobisLaplace':
        K_init = K_mah(X1=X_train, X2=X_train, M=M_rfm, gamma=gamma, var=output_scale,squared=False)
    elif kernel_type == 'LaplaceSquared':
        K_init = K_mah(X1=X_train, X2=X_train, M=M_rfm, gamma=gamma, var=output_scale,squared=True)
    elif kernel_type == 'Matern':
        K_init = K_matern(X1=X_train, X2=X_train, M_=M_rfm, gamma_=gamma, var_=output_scale, numpy_out=True)


    L_init = np.linalg.cholesky(K_init + lam*I_n + 1e-4*I_n) # add small jitter for numerical stability
    w_init = np.linalg.solve(L_init, y_train)
    alpha_init = np.linalg.solve(L_init.T, w_init) # shape (n,)
    y_init = K_init @ alpha_init
    rmse_init = np.sqrt(np.mean((y_train - y_init)**2))
    list_rmse.append(rmse_init)
    list_align_yy.append(kernel_alignment_yy_centered(K_init, y_train.flatten()))

    if K_true is not None:
        if kernel_type == 'MahalanobisLaplace':
            K_init_full = K_mah(X1=X_full, X2=X_full, M=M_rfm, gamma=gamma, var=output_scale,squared=False)
        elif kernel_type == 'LaplaceSquared':
            K_init_full = K_mah(X1=X_full, X2=X_full, M=M_rfm, gamma=gamma, var=output_scale,squared=True)
        elif kernel_type == 'Matern':
            K_init_full = K_matern(X1=X_full, X2=X_full, M_=M_rfm, gamma_=gamma, var_=output_scale, numpy_out=True)
        list_align.append(kernel_alignment(K_true, K_init_full))

    if X_val is not None and y_val is not None:
        if kernel_type == 'MahalanobisLaplace':
            K_tetr = K_mah(X1=X_val, X2=X_train, M=M_rfm, gamma=gamma, var=output_scale,squared=False)
        elif kernel_type == 'LaplaceSquared':
            K_tetr = K_mah(X1=X_val, X2=X_train, M=M_rfm, gamma=gamma, var=output_scale,squared=True)
        elif kernel_type == 'Matern':
            K_tetr = K_matern(X1=X_val, X2=X_train, M_=M_rfm, gamma_=gamma, var_=output_scale, numpy_out=True)

        y_rfm_test = K_tetr @ alpha_init
        rmse_rfm_test = np.sqrt(np.mean((y_val - y_rfm_test)**2))
        list_rmse_rfm_test.append(rmse_rfm_test)
    
    if M_true is not None:
        lam_t, eig_vecs_true = np.linalg.eigh(M_true)
        lam_h, eig_vecs_rfm = np.linalg.eigh(M_rfm)   

        S = np.abs(eig_vecs_true.T @ eig_vecs_rfm)  # k x k, absolute cosines between basis vectors
        #  Hungarian: maximize -> minimize del costo negativo
        row, col = linear_sum_assignment(-S)
        matched_cos = S[row, col]
        avg_cos = matched_cos.mean()
        list_angles.append(avg_cos)
        avg_cos_weighted = np.average(matched_cos, weights=lam_t[row]/lam_t.sum())
        list_angles_weighted.append(avg_cos_weighted)


    if alignf:
        if y_train_full is not None and X_train_full is not None:
            target_kernel = np.outer(y_train_full, y_train_full)
            if kernel_type == 'MahalanobisLaplace':
                K_init = K_mah(X1=X_train_full, X2=X_train_full, M=M_rfm, gamma=gamma, var=output_scale,squared=False)
            elif kernel_type == 'LaplaceSquared':
                K_init = K_mah(X1=X_train_full, X2=X_train_full, M=M_rfm, gamma=gamma, var=output_scale,squared=True)
            elif kernel_type == 'Matern':
                K_init = K_matern(X1=X_train_full, X2=X_train_full, M_=M_rfm, gamma_=gamma, var_=output_scale, numpy_out=True)

        else:
            target_kernel = np.outer(y_train, y_train)

        a_ = np.array([np.trace(target_kernel @ K_init)])
        list_kernels = np.array([K_init])

    if not baseline:
    
        # can happen that ARD is a tuple, in case take the first element
        if isinstance(ARD, tuple):
            ARD = ARD[0]

        # for t in trange(T, desc="RFM Training"):
        for t in range(T):
            if kernel_type == 'MahalanobisLaplace':
                K_m = K_mah(X1=X_train, X2=X_train, M=M_rfm, gamma=gamma, var=output_scale,squared=False)
            elif kernel_type == 'LaplaceSquared':
                K_m = K_mah(X1=X_train, X2=X_train, M=M_rfm, gamma=gamma, var=output_scale,squared=True)
            elif kernel_type == 'Matern':
                K_m = K_matern(X1=X_train, X2=X_train, M_=M_rfm, gamma_=gamma, var_=output_scale, numpy_out=True)

            # Compute alpha (project to SPD only if Cholesky fails)
            try:
                L = np.linalg.cholesky(K_m + lam*I_n + 1e-6*I_n)
            except np.linalg.LinAlgError:
                K_m = project_to_spd(K_m, eps=1e-6)
                K_m = (K_m + K_m.T) / 2
                L = np.linalg.cholesky(K_m + lam*I_n + 1e-6*I_n)

            w = np.linalg.solve(L, y_train)
            alpha = np.linalg.solve(L.T, w) # alpha = (K_m + lam*I)^-1 * y_train, shape (n,)            

            M_rfm = gradient_wrt_X_kern(X_train, alpha, M_rfm, gamma=gamma, eps=eps, norm_control=norm_control, kernel_type=kernel_type, ytr=y_train)
            M_rfm = np.array(M_rfm, dtype=np.float64)
            M_rfm = (M_rfm + M_rfm.T) / 2            
            # ensure M is SPD
            eigs = np.linalg.eigvalsh(M_rfm)
            
            if np.min(eigs) <= 1e-6:
                M_rfm = project_to_spd(M_rfm, eps=1e-5)
                # ensure symmetry
                M_rfm = (M_rfm + M_rfm.T) / 2

            # normalize the trace of M to be d (dimensionality)
            if trace_norm:
                trace = np.trace(M_rfm)
                M_rfm = (d / trace) * M_rfm

            # compute K_rfm with updated M
            if kernel_type == 'MahalanobisLaplace':
                K_rfm = K_mah(X1=X_train, X2=X_train, M=M_rfm, gamma=gamma, var=output_scale, squared=False)
            elif kernel_type == 'LaplaceSquared':
                K_rfm = K_mah(X1=X_train, X2=X_train, M=M_rfm, gamma=gamma, var=output_scale, squared=True)
            elif kernel_type == 'Matern':
                K_rfm = K_matern(X1=X_train, X2=X_train, M_=M_rfm, gamma_=gamma, var_=output_scale, numpy_out=True)

            if K_true is not None:
                if kernel_type == 'MahalanobisLaplace':
                    K_full = K_mah(X1=X_full, X2=X_full, M=M_rfm, gamma=gamma, var=output_scale, squared=False)
                elif kernel_type == 'LaplaceSquared':
                    K_full = K_mah(X1=X_full, X2=X_full, M=M_rfm, gamma=gamma, var=output_scale, squared=True)
                elif kernel_type == 'Matern':
                    K_full = K_matern(X1=X_full, X2=X_full, M_=M_rfm, gamma_=gamma, var_=output_scale, numpy_out=True)

                list_align.append(kernel_alignment(K_true, K_full))

            if each_iter and ARD:
                device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
                torch.set_default_dtype(torch.float32)
                torch.manual_seed(0) # set the seed for reproducibility
                M_rfm, _, _, gamma, output_scale = train_gp_ARD(T=ard_iters, X_train=torch.tensor(X_train, dtype=torch.float32,device=device), y_train=torch.tensor(y_train, dtype=torch.float32,device=device), M_hat=torch.tensor(M_rfm, dtype=torch.float32,device=device), trace_norm=trace_norm, isotropic=isotropic, lr=ard_lr, ls_bounds=tuple(ard_ls_bounds), kernel=ard_kernel)
                # output_scale = 1 # COMMENT IF YOU WANT TO KEEP THE OUTPUT SCALE LEARNED BY ARD
                eigs, _ = np.linalg.eigh(M_rfm)
                if np.min(eigs) < 1e-6:
                    M_rfm = project_to_spd(M_rfm, eps=1e-6)
                    # ensure symmetry
                    M_rfm = (M_rfm + M_rfm.T) / 2
                if kernel_type == 'MahalanobisLaplace':
                    K_rfm = K_mah(X1=X_train, X2=X_train, M=M_rfm, gamma=gamma, var=output_scale, squared=False)
                elif kernel_type == 'LaplaceSquared':
                    K_rfm = K_mah(X1=X_train, X2=X_train, M=M_rfm, gamma=gamma, var=output_scale, squared=True)
                elif kernel_type == 'Matern': 
                    K_rfm = K_matern(X1=X_train, X2=X_train, M_=M_rfm, gamma_=gamma, var_=output_scale, numpy_out=True)

            if alignf:
                a_ = np.append(a_, np.trace(target_kernel @ K_rfm))
                list_kernels = np.append(list_kernels, [K_rfm], axis=0)

            try:
                L = np.linalg.cholesky(K_rfm + lam*I_n + 1e-4*I_n)
            except np.linalg.LinAlgError:
                K_rfm = project_to_spd(K_rfm, eps=1e-6)
                K_rfm = (K_rfm + K_rfm.T) / 2
                L = np.linalg.cholesky(K_rfm + lam*I_n + 1e-4*I_n)
                
            w = np.linalg.solve(L, y_train)
            alpha = np.linalg.solve(L.T, w) # shape (n,)
            y_rfm = K_rfm @ alpha
            rmse_rfm = np.sqrt(np.mean((y_train - y_rfm)**2))

            list_rmse.append(rmse_rfm)
            # compute the alignment with target kernel yy^T
            list_align_yy.append(kernel_alignment_yy_centered(K_rfm, y_train.flatten()))

            if X_val is not None and y_val is not None:
                if kernel_type == 'MahalanobisLaplace':
                    K_tetr = K_mah(X1=X_val, X2=X_train, M=M_rfm, gamma=gamma, var=output_scale, squared=False)
                elif kernel_type == 'LaplaceSquared':
                    K_tetr = K_mah(X1=X_val, X2=X_train, M=M_rfm, gamma=gamma, var=output_scale, squared=True)
                elif kernel_type == 'Matern':
                    K_tetr = K_matern(X1=X_val, X2=X_train, M_=M_rfm, gamma_=gamma, var_=output_scale, numpy_out=True)
                y_rfm_test = K_tetr @ alpha
                rmse_rfm_test = np.sqrt(np.mean((y_val - y_rfm_test)**2))
                list_rmse_rfm_test.append(rmse_rfm_test)

            if M_true is not None:
                _, eig_vecs_rfm = np.linalg.eigh(M_rfm)

                S = np.abs(eig_vecs_true.T @ eig_vecs_rfm)  # k x k, absolute cosines between basis vectors
                #  Hungarian: maximize -> minimize the negative cost
                row, col = linear_sum_assignment(-S)
                matched_cos = S[row, col]
                avg_cos = matched_cos.mean()
                list_angles.append(avg_cos)
                avg_cos_weighted = np.average(matched_cos, weights=lam_t[row]/lam_t.sum())
                list_angles_weighted.append(avg_cos_weighted)

        if not each_iter and ARD:
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            torch.set_default_dtype(torch.float32)
            torch.manual_seed(0) # set the seed for reproducibility
            M_rfm, _, _, gamma, output_scale = train_gp_ARD(T=ard_iters, X_train=torch.tensor(X_train, dtype=torch.float32,device=device), y_train=torch.tensor(y_train, dtype=torch.float32,device=device), M_hat=torch.tensor(M_rfm, dtype=torch.float32,device=device), trace_norm=trace_norm, isotropic=isotropic, lr=ard_lr, ls_bounds=tuple(ard_ls_bounds), kernel=ard_kernel)
            # output_scale = 1 # UNCOMMENT IF YOU WANT TO KEEP THE OUTPUT SCALE LEARNED BY ARD
            eigs, _ = np.linalg.eigh(M_rfm)
            if np.min(eigs) < 1e-6:
                M_rfm = project_to_spd(M_rfm, eps=1e-6)
                # ensure symmetry
                M_rfm = (M_rfm + M_rfm.T) / 2
            
            if kernel_type == 'MahalanobisLaplace':
                K_rfm = K_mah(X1=X_train, X2=X_train, M=M_rfm, gamma=gamma, var=output_scale, squared=False)
            elif kernel_type == 'LaplaceSquared':
                K_rfm = K_mah(X1=X_train, X2=X_train, M=M_rfm, gamma=gamma, var=output_scale, squared=True)
            elif kernel_type == 'Matern': 
                K_rfm = K_matern(X1=X_train, X2=X_train, M_=M_rfm, gamma_=gamma, var_=output_scale, numpy_out=True)

            if alignf:
                a_ = np.append(a_, np.trace(target_kernel @ K_rfm))
                list_kernels = np.append(list_kernels, [K_rfm], axis=0)
             

        # from list of kernels compute the M of alignf, which his defined as <K_kc,K_lc>F with k and l in 1..T
        if alignf:
            num_kernels = list_kernels.shape[0]
            print(f"Computing alignment-based weights over {num_kernels} kernels.")
            M_alignf = np.zeros((num_kernels, num_kernels))
            H = np.eye(n) - (np.ones((n,1)) @ np.ones((1,n)))/n
            for i in range(num_kernels):
                # center the i-th kernel
                K_ic = H @ list_kernels[i] @ H
                for j in range(num_kernels):
                    if j != i:
                        K_jc = H @ list_kernels[j] @ H
                        M_alignf[i,j] = np.sum(K_ic * K_jc)
                    else:
                        M_alignf[i,j] = np.sum(K_ic * K_ic)

            # solve the quadratic program to find the optimal weights
            # let's minimize v^tMv - 2v^t a , initialize v= 0 then implement Projected Gradient Descent (PGD)
            v = np.zeros(num_kernels)
            eta = 1 / (2 * np.linalg.norm(M_alignf, ord=2))  # step size
            num_iters = 2500
            patience = 50
            count = 0   
            tol = 1e-6

            # ensure M_alignf is SPD
            M_alignf = project_to_spd(M_alignf, eps=1e-3)
            M_rfm += 1e-12 * np.trace(M_rfm)/d * np.eye(d) # add small jitter to the diagonal to ensure SPD
            M_rfm = 0.5*(M_rfm + M_rfm.T)


            # for _ in trange(num_iters):
            for _ in range(num_iters):
                grad = 2 * M_alignf @ v - 2 * a_  # gradient
                v_next = v - eta * grad  # gradient step
                v_next = np.maximum(v_next, 0.0)  # projection onto non-negative orthant
                # early stopping condition if there is a convergence
                r = v - np.maximum(v - eta * grad, 0.0)
                if np.linalg.norm(r) <= tol:
                    count += 1
                    if count >= patience:
                        break
                else:
                    count = 0

                v = v_next

            mu_star = v / (np.linalg.norm(v) + 1e-12)  # normalize to sum to 1

            print(f"Optimal alignment weights: {mu_star}")

            # compute the final kernel as convex combination
            K_rfm = np.zeros_like(list_kernels[0])

            for i in range(num_kernels):
                K_rfm += mu_star[i] * list_kernels[i]

        try:
            L = np.linalg.cholesky(K_rfm + lam*I_n + 1e-4*I_n)
        except np.linalg.LinAlgError:
            K_rfm = project_to_spd(K_rfm, eps=1e-6)
            K_rfm = (K_rfm + K_rfm.T) / 2
            L = np.linalg.cholesky(K_rfm + lam*I_n + 1e-4*I_n)
        w = np.linalg.solve(L, y_train)
        alpha = np.linalg.solve(L.T, w) # shape (n,)
        y_rfm = K_rfm @ alpha
        rmse_rfm = np.sqrt(np.mean((y_train - y_rfm)**2))
        list_rmse.append(rmse_rfm)
        list_align_yy.append(kernel_alignment_yy_centered(K_rfm, y_train.flatten()))

        if X_val is not None and y_val is not None:
                if kernel_type == 'MahalanobisLaplace':
                    K_tetr = K_mah(X1=X_val, X2=X_train, M=M_rfm, gamma=gamma, var=1.0, squared=False)
                elif kernel_type == 'LaplaceSquared':
                    K_tetr = K_mah(X1=X_val, X2=X_train, M=M_rfm, gamma=gamma, var=1.0, squared=True)
                elif kernel_type == 'Matern':
                    K_tetr = K_matern(X1=X_val, X2=X_train, M_=M_rfm, gamma_=gamma, var_=1.0, numpy_out=True)
                y_rfm_test = K_tetr @ alpha
                rmse_rfm_test = np.sqrt(np.mean((y_val - y_rfm_test)**2))
                list_rmse_rfm_test.append(rmse_rfm_test)

        if M_true is not None:
            _, eig_vecs_rfm = np.linalg.eigh(M_rfm)
            S = np.abs(eig_vecs_true.T @ eig_vecs_rfm)  # k x k, absolute cosines between basis vectors
            #  Hungarian: maximize -> minimize del costo negativo
            row, col = linear_sum_assignment(-S)
            matched_cos = S[row, col]
            avg_cos = matched_cos.mean()
            list_angles.append(avg_cos)
            avg_cos_weighted = np.average(matched_cos, weights=lam_t[row]/lam_t.sum())
            list_angles_weighted.append(avg_cos_weighted)
        
    else:
        alpha = alpha_init
        M_rfm = np.eye(d)
        K_rfm = K_init

    # final check of M_rfm SPD
    eigs = np.linalg.eigvalsh(M_rfm)
    if np.min(eigs) <= 1e-6:
        M_rfm = project_to_spd(M_rfm, eps=1e-6)
        # ensure symmetry
        M_rfm = (M_rfm + M_rfm.T) / 2
        
    return M_rfm, alpha, list_align, list_rmse, gamma, K_rfm, list_align_yy, list_rmse_rfm_test if X_val is not None and y_val is not None else None, list_angles, list_angles_weighted, output_scale


class MahalanobisLaplaceKernel_ARD(gpytorch.kernels.Kernel):
    """
    Mahalanobis Laplace Kernel with Automatic Relevance Determination (ARD).
    
    Computes K(x, y) = exp(-||x - y||_M / ls) where ||x - y||_M = sqrt((x - y)^T M (x - y))
    and M = diag(w^2) is a diagonal metric with learnable ARD weights w. Length-scale ls is also learnable.
    
    Args:
        input_dim (int): Input dimensionality.
        trace_norm (bool): Normalize w to satisfy ||w||^2 = d if True (default: True).
        isotropic (bool): If True, use isotropic metric (single shared w); if False, learn per-dimension w (default: False).
        squared (bool): kept for compatibility, same as kind='squared'.
        kind (str): 'laplace' exp(-r / ls) (thesis), 'squared' exp(-(r / ls)^2), or 'matern' (Matern 3/2,
            (1 + sqrt3 r / ls) exp(-sqrt3 r / ls), added 2026-12-16). Default: 'squared' if squared else 'laplace'.
    
    Attributes:
        raw_w (Parameter): Raw unconstrained ARD weights (d,), transformed as w via Positive constraint.
        raw_ls (Parameter): Raw unconstrained length-scale, constrained to [0.05, 5.0].
        w (property): Scaled weights ensuring ||w||^2 = d if trace_norm=True.
        ls (property): Length-scale parameter with safety checks.
    
    Methods:
        forward(x1, x2, diag=False): Compute kernel between x1 and x2. Returns (n1, n2) or (n1,) if diag=True.
        metric_matrix(): Returns M = diag(w^2) as diagonal matrix.
    """
    is_stationary = True
    def __init__(self, input_dim, trace_norm=True, isotropic=False, ls_bounds=(0.05, 5.0), squared=False, kind=None,
                 **kwargs):
        super().__init__()
        self.input_dim = input_dim
        # 'laplace' (thesis): exp(-r / ls); 'squared': exp(-(r / ls)^2); 'matern': (1 + sqrt3 r/ls) exp(-sqrt3 r/ls)
        kind = kind or ("squared" if squared else "laplace")
        if kind not in ("laplace", "squared", "matern"):
            raise ValueError(f"kind must be 'laplace', 'squared' or 'matern', got {kind!r}")
        self.kind = kind
        self.squared = kind == "squared"
        # w > 0 so M = diag(w^2), w = 1/ell
        self.isotropic = isotropic
        if not self.isotropic:
            # if not isotropic, learn a separate w for each dimension, otherwise we just want to learn gamma (isotropic)
            self.register_parameter("raw_w", torch.nn.Parameter(torch.zeros(input_dim)))
            self.register_constraint("raw_w", Positive())
        # initialize ls, ls > 0, ls corresponds to 1/gamma in RFM
        self.register_parameter("raw_ls", torch.nn.Parameter(torch.tensor(1.0, dtype=torch.float32)))
        # self.register_constraint("raw_ls", Positive())
        self.register_constraint("raw_ls", Interval(*ls_bounds))  # default [0.05, 5] as in the thesis
        self.trace_norm = trace_norm

    @property
    def w(self):
        """
        Returns the scaled w parameters ensuring ||w||^2 = d.
        """
        # retrieve w and set a constraint: ||w||^2 = d  => tr(M)=d
        w = self.raw_w_constraint.transform(self.raw_w)

        if self.trace_norm:
            w = (self.input_dim / (torch.sum(w**2) + 1e-6))**0.5 * w
        return w  
    
    @property
    def ls(self):
        """
        Returns the length-scale parameter.
        """
        ls_ = self.raw_ls_constraint.transform(self.raw_ls)
        if ls_ < 1e-2 or ls_ is None or torch.isnan(ls_):
            ls_ = torch.tensor(1e-2, device=self.raw_ls.device)
        return ls_

    def forward(self, x1, x2, diag=False, **params):
        """
        Compute the Mahalanobis Laplace kernel between x1 and x2.
        """
        # scale inputs by w for each dimension (ARD)
        # ensure to be in the same device as x1, x2
        x1 = x1.to(self.ls.device)
        x2 = x2.to(self.ls.device)
        if self.isotropic:
            x1s = x1; x2s = x2
        else:
            x1s = x1 * self.w; x2s = x2 * self.w
        if diag:
            return x1s.new_ones(x1s.shape[-2])   # return 1 on the diagonal 
        # compute pairwise L2 distances, memory O(n1*n2)
        r = self.covar_dist(x1s, x2s, square_dist=False, **params)  # [n1, n2]
        ls = self.ls.to(x1.device)
        ls = torch.clamp(ls, min=x1.new_tensor(1e-2))
        if self.kind == "squared":
            return torch.exp(-(r / ls) ** 2)  # squared exponential with the same metric
        if self.kind == "matern":
            s = (3.0 ** 0.5) * r / ls
            return (1.0 + s) * torch.exp(-s)  # Matern 3/2 with length-scale ls
        return torch.exp(- r / ls)  # Mahalanobis Laplace kernel

    @torch.no_grad()
    def metric_matrix(self):
        return torch.diag(self.w**2) # Since we initialize w = sqrt(v) = 1/ell, and also in the forward we scale by w, the metric matrix is M = diag(w^2)


class ExactGP(gpytorch.models.ExactGP):
    """
    Exact GP model with Mahalanobis Laplace Kernel and ARD.
    
    Wrapper around GPyTorch's ExactGP with zero mean and ScaleKernel for learning
    output scale during training.
    
    Args:
        x (Tensor): Training inputs (n, d).
        y (Tensor): Training targets (n,).
        likelihood (Likelihood): GPyTorch likelihood (e.g., GaussianLikelihood).
        base_kernel (Kernel): Base kernel (e.g., MahalanobisLaplaceKernel_ARD).
    
    Methods:
        forward(x): Return MultivariateNormal distribution for input x.
    """
    def __init__(self, x, y, likelihood, base_kernel):
        super().__init__(x, y, likelihood)
        self.mean_module  = gpytorch.means.ZeroMean() # zero mean
        self.covar_module = gpytorch.kernels.ScaleKernel(base_kernel) # defines kernel with learnable metric matrix M, initialize with full_metric=False so diagonal (ARD)
    
    def forward(self, x):
        return gpytorch.distributions.MultivariateNormal(
            self.mean_module(x), self.covar_module(x)
        )
    

def train_gp_ARD(T, X_train, y_train, X_test=None, y_test=None, M_hat=None, trace_norm=True, isotropic=False, lr=0.001,
                 ls_bounds=(0.05, 5.0), kernel='laplace'):
    """
    Train GP with Mahalanobis Laplace Kernel and ARD.
    
    Learns a diagonal metric M = diag(w^2) via GP-ARD by rotating data by M_hat's
    eigenvectors, training a MahalanobisLaplaceKernel_ARD with Adam optimizer and
    early stopping, then rotating back to original space.
    This is done to rescale the results obtained with RFM methods.
        
    Args:
        T (int): Number of training iterations.
        X_train (Tensor): Training inputs (n, d), float32.
        y_train (Tensor): Training targets (n,), float32.
        X_test (Tensor, optional): Test inputs (m, d).
        y_test (Tensor, optional): Test targets (m,).
        M_hat (ndarray or Tensor): Initial SPD metric (d, d) for rotation.
        trace_norm (bool): Normalize w to ||w||^2 = d if True (default: True).
        isotropic (bool): Use isotropic metric if True (default: False).
        kernel (str): kernel of the ARD fit. 'laplace' (thesis, Sec. 4.2): exp(-r / ls), gamma = 1 / ls;
            'squared': exp(-(r / ls)^2), gamma = 1 / ls^2 (same form as the 'LaplaceSquared' kernel exp(-gamma r^2));
            'matern': Matern 3/2 (1 + sqrt3 r / ls) exp(-sqrt3 r / ls), gamma = sqrt3 / ls (same form as the Matern
            kernel of rfm_torch with matern_ls='gamma', (1 + gamma r) exp(-gamma r)).
            In all cases out_scale * k(M_star, gamma_ard) is the kernel the ARD GP fitted.
    
    Returns:
        tuple: (M_star, model, likelihood, gamma_ard, out_scale).
            - M_star: Learned SPD metric (d, d), float32.
            - model: Trained ExactGP instance.
            - likelihood: GaussianLikelihood instance.
            - gamma_ard: Inverse of learned length-scale (1/ls).
            - out_scale: Learned kernel output scale.
    
    Notes:
        - Uses median heuristic for length-scale initialization.
        - Early stopping with patience=30 based on marginal log-likelihood.
        - Returns M_star = U @ diag(w_opt^2) @ U.T in original space.
    """
    # make sure y_train is of shape (n,)
    if len(y_train.shape) > 1 and y_train.shape[1] == 1:
        y_train = y_train.flatten()
    if X_test is not None and y_test is not None and len(y_test.shape) > 1 and y_test.shape[1] == 1:
        y_test = y_test.flatten()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.set_default_dtype(torch.float32)
    dtype = torch.float32

    X_train = X_train.to(device, dtype=dtype)
    y_train = y_train.to(device, dtype=dtype)
    if X_test is not None and y_test is not None:
        X_test = X_test.to(device, dtype=dtype)
        y_test = y_test.to(device, dtype=dtype)

    patience = 30 # patience for early stopping
    best_loss = float('inf')
    wait = 0

    # Rotate the data in order to change of basis according to M_hat
    if isinstance(M_hat, torch.Tensor):
        M_hat = M_hat.cpu().numpy()

    evals, U = np.linalg.eigh(M_hat)
    evals = np.clip(evals, 0.0, None)
    # convert U to torch tensor
    U = torch.from_numpy(U).float()
    U = U.to(device, dtype=dtype)
    Z = X_train @ U # rotated inputs

    likelihood = gpytorch.likelihoods.GaussianLikelihood().to(device) # define Gaussian likelihood
    if kernel not in ('laplace', 'squared', 'matern'):
        raise ValueError(f"kernel must be 'laplace', 'squared' or 'matern', got {kernel!r}")
    kernel_name = kernel
    kernel = MahalanobisLaplaceKernel_ARD(input_dim=Z.shape[1],trace_norm=trace_norm, isotropic=isotropic, ls_bounds=ls_bounds, kind=kernel_name).to(device) # define kernel with learnable metric matrix M, initialize with full_metric=False so diagonal (ARD)
    with torch.no_grad():
        # initialize  w0 = sqrt(v) = 1/ell0
        if not isotropic:
            w0 = torch.from_numpy(np.sqrt(evals + 1e-5)).to(device, dtype=dtype)  # add small value to avoid zero
            kernel.raw_w.copy_(kernel.raw_w_constraint.inverse_transform(w0)) # initialize w
            Zs = Z * kernel.w            # apply ARD init
        else:
            Zs = Z * torch.from_numpy(np.sqrt(evals + 1e-5)).to(device, dtype=dtype) # add small value to avoid zero
        r  = torch.cdist(Zs, Zs, p=2) # pairwise L2 distances
        # upper triangle without diagonal (pairwise distances); a boolean mask selects the same elements in the same
        # order as triu_indices but needs n^2 bytes instead of 8 n^2 bytes of int64 indices
        r_ut = r[torch.ones_like(r, dtype=torch.bool).triu_(diagonal=1)]
        ls0 = torch.median(r_ut[r_ut > 0]) # median heuristic for length-scale
        # check if the value in the ls0 tensor is nan
        if torch.isnan(ls0):
            ls0 = torch.tensor(1,device=device,dtype=dtype)
        # ls0 = torch.clamp(ls0, min=1e-3, max=1e3)
        # kernel.raw_ls.copy_(kernel.raw_ls_constraint.inverse_transform(ls0))
        ls0 = torch.clamp(ls0, min=1e-3, max=1e3)
        # the length-scale is constrained to [0.05, 5]: an initial value outside this interval made raw_ls NaN
        # (inverse sigmoid of a value > 1), so that ls fell back to 1e-2 (gamma = 100). Clip it into the interval.
        lo, hi = kernel.raw_ls_constraint.lower_bound.item(), kernel.raw_ls_constraint.upper_bound.item()
        ls0 = torch.clamp(ls0, min=lo + 1e-4 * (hi - lo), max=hi - 1e-4 * (hi - lo))
        kernel.raw_ls.copy_(kernel.raw_ls_constraint.inverse_transform(ls0))
        if not torch.isfinite(kernel.raw_ls).all():
            raise FloatingPointError(f"invalid initial length-scale {ls0.item()}")

    model = ExactGP(Z, y_train, likelihood, base_kernel=kernel).to(device)

    # training (marginal log-likelihood)
    model.train(); likelihood.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr) #0.01

    mll = gpytorch.mlls.ExactMarginalLogLikelihood(likelihood, model)
    losses = []

    model = model.to(device, dtype=dtype); likelihood = likelihood.to(device, dtype=dtype)

    early_stop = False  # diagnostics: did the ARD fit stop early or at the iteration limit T?
    # for _ in trange(T, desc="Training GP"):  # not needed to do many iterations since warm-start
    for _ in range(T):
        model.train(); likelihood.train()
        optimizer.zero_grad()
        out = model(Z)
        loss = -mll(out, y_train)  # negative log marginal likelihood
        loss.backward()
        optimizer.step()
        losses.append(loss.item())

        # define early stopping with a percentage of tolerance (to not hardcode 1e-6)
        atol = 10 * np.finfo(np.float32).eps * max(1.0, best_loss) # absolute tolerance for early stopping
        if best_loss == float('inf') or loss.item() < best_loss - atol:
            best_loss = loss.item()
            wait = 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= patience:
                # print(f"Early stopping at iteration {_+1}")
                early_stop = True
                if 'best_state' in locals():
                    model.load_state_dict(best_state, strict=True)
                break


    model.ard_steps, model.ard_early_stop = len(losses), early_stop  # diagnostics only
    model.eval(); likelihood.eval()
    if not isotropic:
        with torch.no_grad(), gpytorch.settings.fast_pred_var():
            w_opt = model.covar_module.base_kernel.w.detach().cpu().numpy() # learned w
    else:
        w_opt = np.sqrt(evals + 1e-8)  # add small value to avoid zero

    ls_opt = model.covar_module.base_kernel.ls.detach().cpu().numpy().item()
    gamma_ard = {'laplace': 1.0 / ls_opt, 'squared': 1.0 / ls_opt ** 2, 'matern': 3.0 ** 0.5 / ls_opt}[kernel_name]

    # convert U to numpy again
    U = U.cpu().numpy()

    M_star  = U @ np.diag(w_opt**2) @ U.T   # SPD matrix M = U * diag(w^2) * U^T

    M_star = M_star.astype(np.float32)

    if np.min(w_opt) < 1e-6:
        M_star = project_to_spd(M_star, eps=1e-6)
        # ensure symmetry    
        M_star = (M_star + M_star.T) / 2

    out_scale = model.covar_module.outputscale.detach().cpu().numpy().item()
    return M_star, model, likelihood, gamma_ard, out_scale