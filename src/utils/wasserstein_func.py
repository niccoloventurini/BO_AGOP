# from utils import K_mah
import numpy as np
import torch
import gpytorch
from scipy.spatial.distance import cdist
from scipy.stats import norm


def K_mah(X1, X2=None, M=None, gamma=1.0, var=1.0):
    """
    Compute Mahalanobis kernel matrix: K_ij = var * exp(-gamma * d_ij).

    Parameters
    ----------
    X1, X2 : array-like or torch.Tensor, shape (n, d)
        Input points (X2 can be None to use X1).
    M : array-like, shape (d, d)
        Inverse covariance (VI) required by scipy's mahalanobis metric.
    gamma : float
        Exponential scale (default 1.0).
    var : float
        Amplitude multiplier (default 1.0).

    Returns
    -------
    K : numpy.ndarray, shape (n1, n2)
        Kernel matrix.
    """
    if X2 is None:
        X2 = X1
    # check if X1 and X2 are cuda tensors
    if not isinstance(X1, np.ndarray):
        X1 = np.asarray(X1.cpu())
    if not isinstance(X2, np.ndarray):
        X2 = np.asarray(X2.cpu())
    dist = cdist(X1, X2, metric='mahalanobis', VI=M) # mahalanobis distances shape (n1,n2), d_ij = sqrt((x_i - x_j)^T * M * (x_i - x_j))
    
    return var * np.exp(-gamma * dist) # K_ij = var * exp(-gamma * d_ij) shape (n,n)



def cholesky_psd(K, jitter=1e-6, max_tries=3):
    """Compute the Cholesky decomposition of a positive semi-definite matrix K.
    If K is not positive definite, add jitter to the diagonal until it is.
    """
    K = 0.5 * (K + K.T)
    for _ in range(max_tries):
        try:
            return np.linalg.cholesky(K + jitter*np.eye(len(K)))
        except np.linalg.LinAlgError:
            jitter *= 10.0
    raise np.linalg.LinAlgError("K is not positive definite even after adding jitter.")


def solve_spd(L, B):
    return np.linalg.solve(L.T, np.linalg.solve(L, B))

# implement the bures metric
def sqrtm_psd(A): 
    # w, V = np.linalg.eigh((A + A.T)/2) 
    # w = np.clip(w, 0, None) 
    # return V @ np.diag(np.sqrt(w)) @ V.T
    w, V = torch.linalg.eigh((A + A.T)/2)
    w = torch.clamp(w, min=0.0) 
    return V @ torch.diag(torch.sqrt(w)) @ V.T

def bures_metric(sigma1, sigma2):
    """Compute the Bures metric between two covariance matrices."""
    # Compute the square root of sigma1
    sqrt_sigma1 = sqrtm_psd(sigma1)

    # Compute the product sqrt(sigma1) * sigma2 * sqrt(sigma1)
    prod = sqrt_sigma1 @ sigma2 @ sqrt_sigma1

    # Compute the square root of the product
    sqrt_prod = sqrtm_psd(prod)

    # Compute the Bures distance
    bures_distance = np.trace(sigma1 + sigma2 - 2 * sqrt_prod)

    return bures_distance

def compute_bures_wasserstein(X_train, X_test, M_true, gamma_true, M_mod, gamma_mod, sigma_true=0.0, sigma_mod=0.0, ftr=None):
    """
    Compute KL divergence KL[N(mu_true, Sigma_true) || N(mu_mod, Sigma_mod)]
    between the true GP posterior and an approximate GP posterior at X_test.
    Parameters
    ----------
    X_train : ndarray (n, d)
        Training inputs.
    X_test : ndarray (m, d)
        Test inputs (m must equal test_n).
    M_true, gamma_true : array-like, float
        Kernel parameters for the true GP (passed to K_mah).
    M_mod, gamma_mod : array-like, float
        Kernel parameters for the approximate/model GP (passed to K_mah).
    sigma_true : float
        Noise standard deviation for the true GP.
    sigma_mod : float
        Noise standard deviation for the approximate GP.
    Returns
    -------
    kl_total : float
        Total KL divergence.
    cov_term : float
        Covariance term of the KL divergence.
    mean_term : float
        Mean term of the KL divergence.
    Notes
    -----
    This function assumes that the input arrays are all properly shaped and that the kernel functions are well-defined.
    Uses K_mah, cholesky_psd and solve_spd. Small jitter is added before Cholesky for numerical stability.
    """
    # Kernel blocchi: true
    Ktr_true  = K_mah(X_train, X_train, M_true, gamma_true, var=1)
    Kte_true  = K_mah(X_test,  X_test,  M_true, gamma_true, var=1)
    Ktetr_true= K_mah(X_test,  X_train, M_true, gamma_true, var=1)

    # Kernel blocchi: modello
    Ktr_mod   = K_mah(X_train, X_train, M_mod, gamma_mod, var=1)
    Kte_mod   = K_mah(X_test,  X_test,  M_mod, gamma_mod, var=1)
    Ktetr_mod = K_mah(X_test,  X_train, M_mod, gamma_mod, var=1)

    # Training matrix con rumore (anche micro)
    Ky_true = Ktr_true + (sigma_true**2 + 1e-10)*np.eye(len(X_train))
    Ky_mod  = Ktr_mod  + (sigma_mod**2  + 1e-10)*np.eye(len(X_train))

    # Cholesky e solve
    Ltr_true = cholesky_psd(Ky_true)
    Ltr_mod  = cholesky_psd(Ky_mod)

    C_true = solve_spd(Ltr_true, Ktetr_true.T)     # (Ky_true)^{-1} K_*X^T
    C_mod  = solve_spd(Ltr_mod,  Ktetr_mod.T)      # (Ky_mod)^{-1}  K_*X^T

    Cov_te     = Kte_true - Ktetr_true @ C_true
    Cov_te_mod = Kte_mod  - Ktetr_mod  @ C_mod

    # (opzionale) stabilizzazione minima sulle Cov_te(_mod)
    Cov_te     = 0.5*(Cov_te+Cov_te.T)
    Cov_te_mod = 0.5*(Cov_te_mod+Cov_te_mod.T)

    bures = bures_metric(Cov_te, Cov_te_mod)

    alpha_true = solve_spd(Ltr_true, ftr)          # (Ky_true)^{-1} ftr
    alpha_mod  = solve_spd(Ltr_mod,  ftr)          # (Ky_mod)^{-1} ftr  <-- STESSI DATI!

    mu_te     = Ktetr_true @ alpha_true
    mu_te_mod = Ktetr_mod  @ alpha_mod

    mean_term = np.linalg.norm(mu_te - mu_te_mod)**2

    wasserstein = mean_term + bures

    return bures, wasserstein, mean_term


def gaussian_wasserstein2(mu0, S0, mu1, S1) -> torch.Tensor:
    """W2(N0,N1) for gaussians: sqrt( ||mu0-mu1||^2 + Tr(S0+S1 - 2 (S1^{1/2} S0 S1^{1/2})^{1/2}) )."""
    diff2 = torch.sum((mu0 - mu1)**2)
    S1_sqrt = sqrtm_psd(S1)
    A = S1_sqrt @ S0 @ S1_sqrt
    A_sqrt = sqrtm_psd(A)
    trace_term = torch.trace(S0 + S1 - 2*A_sqrt)
    return torch.sqrt(torch.clamp(diff2 + trace_term, min=0.0)), trace_term, diff2

def gp_posterior_latent(model: gpytorch.models.ExactGP, Xstar: torch.Tensor):
    model.eval()
    with torch.no_grad(), gpytorch.settings.fast_pred_var():
        mvn = model(Xstar)  # MultivariateNormal on latent f_*
        mu = mvn.mean       # shape [m]
        S  = mvn.covariance_matrix  # shape [m,m]
    return mu, S



def apply_var_scale_to_model(model: gpytorch.models.ExactGP, c: float):
    """
    Multiply the kernel outputscale by c, in-place.
    Works for models with covar_module = ScaleKernel(...).
    """
    assert c > 0, "Scaling factor c must be positive."
    cm = model.covar_module
    if not isinstance(cm, gpytorch.kernels.ScaleKernel):
        raise TypeError("The covar_module is not a ScaleKernel: wrap the kernel in ScaleKernel.")

    with torch.no_grad():
        # Current value (positive)
        os_val = cm.outputscale.detach() * float(c)
        # Convert to raw parameter via its constraint
        inv = cm.raw_outputscale_constraint.inverse_transform
        cm.raw_outputscale.copy_(inv(os_val.to(cm.raw_outputscale.dtype)))

def nlpd_and_coverage(y_true, mu_pred, var_pred, alpha=0.95, eps=1e-12):
    """
    y_true, mu_pred, var_pred: array shape (n_test,)
    Returns:
      nlpd_mean: mean of the Negative Log Predictive Density
      coverage: fraction of points within the (1-alpha) interval (default 95%)
      nlpd_per_point: array for any further analysis
    """
    y_true  = np.asarray(y_true).ravel()
    mu_pred = np.asarray(mu_pred).ravel() 
    var_pred = np.asarray(var_pred).ravel()
    std_pred = np.sqrt(np.maximum(var_pred, eps))

    # NLPD for gaussian predictive
    nlpd_pp = 0.5*np.log(2*np.pi*std_pred**2) + 0.5*((y_true - mu_pred)/std_pred)**2
    # nlpd_pp = np.log(2*np.pi*std_pred**2)
    nlpd_mean = float(np.mean(nlpd_pp))

    # Coverage @ (100*alpha)%
    z = (y_true - mu_pred)/std_pred
    z_thr = norm.ppf(0.5*(1+alpha))  # ~1.96 per 95%
    covered = (np.abs(z) <= z_thr)
    coverage = float(np.mean(covered))

    return nlpd_mean, coverage

def cov_shape_metrics(S_pred, S_true, jitter=1e-8):
    """
    S_pred, S_true: matrices (n_test x n_test), symmetric PSD
    Returns:
      delta_logdet: log|S_pred| - log|S_true|
      trace_ratio : tr(S_pred) / tr(S_true)
    """
    S_pred = 0.5*(S_pred + S_pred.T)
    S_true = 0.5*(S_true + S_true.T)

    # eigenvalues (stable for PSD) + adaptive jitter
    lam_pred = np.linalg.eigvalsh(S_pred + jitter*np.eye(S_pred.shape[0]))
    lam_true = np.linalg.eigvalsh(S_true + jitter*np.eye(S_true.shape[0]))

    lam_pred = np.clip(lam_pred, 0.0, None)
    lam_true = np.clip(lam_true, 0.0, None)

    # logdet from eigenvalues
    logdet_pred = np.sum(np.log(lam_pred + 1e-300))
    logdet_true = np.sum(np.log(lam_true + 1e-300))
    delta_logdet = float(logdet_pred - logdet_true)

    trace_ratio = float(np.sum(lam_pred) / max(np.sum(lam_true), 1e-300))
    return delta_logdet, trace_ratio
