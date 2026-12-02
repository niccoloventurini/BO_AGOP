import numpy as np
from scipy.spatial.distance import cdist
from .k_matern import K_matern
import torch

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


def _metric_factor_np(M):
    """Return F such that M = F F^T (Cholesky, fallback to eigen-sqrt if M is only PSD)."""
    M = 0.5 * (M + M.T)
    try:
        return np.linalg.cholesky(M)
    except np.linalg.LinAlgError:
        w, U = np.linalg.eigh(M)
        return U * np.sqrt(np.clip(w, 0, None))

def mahalanobis_cdist(X1, X2, M):
    """Same as cdist(X1, X2, 'mahalanobis', VI=M), but much faster."""
    F = _metric_factor_np(M)
    return cdist(X1 @ F, X2 @ F, metric='euclidean')


def K_mah(X1, X2=None, M=None, gamma=1.0, var=1.0, numpy_out=True, squared=False):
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
        X1 = np.asarray(X1.to('cpu'))
    if not isinstance(X2, np.ndarray):
        X2 = np.asarray(X2.to('cpu'))
    if not isinstance(M, np.ndarray):
        M = np.asarray(M.to('cpu'))
    # check if M is spd
    eigvals = np.linalg.eigvalsh(M)
    if np.any(eigvals <= 1e-6):
        M = project_to_spd(M)
        
    dist = mahalanobis_cdist(X1, X2, M) # mahalanobis distances shape (n1,n2), d_ij = sqrt((x_i - x_j)^T * M * (x_i - x_j))
    if squared:
        dist = dist**2 # squared distances
    
    if numpy_out:
        return var * np.exp(-gamma * dist) # K_ij = var * exp(-gamma * d_ij) shape (n,n)
    else:
        return var * torch.exp(-gamma * torch.tensor(dist))

def cholesky_psd(K, jitter=1e-6, max_tries=3):
    """
    Compute the Cholesky decomposition of a positive semi-definite matrix K.
    If K is not positive definite, add jitter to the diagonal until it is.
    """
    K = 0.5 * (K + K.T)
    for _ in range(max_tries):
        try:
            return np.linalg.cholesky(K + jitter*np.eye(len(K)))
        except np.linalg.LinAlgError:
            jitter *= 10.0
    raise np.linalg.LinAlgError("K is not positive definite even after adding jitter.")

def create_synthetic_data(n=100, d=2, gamma=1.0, var=1.0, rotate=False, seed=0, isotropic=False):
    """
    Create synthetic data using the Laplace kernel, sampling from the GP prior. 
    This function generates n data points in d dimensions and it is possible to have rotated axes.
    There is a random kernel which can be retrieved (K), as well as the true length-scales (ls_true) and precision matrix (M_true).

    Parameters
    ----------
    n : int
        Number of data points.
    d : int
        Input dimension.
    gamma : float
        Exponential scale of the Laplace kernel.
    var : float
        Amplitude of the Laplace kernel.
    rotate : bool
        Whether to rotate the axes using a random orthogonal matrix.
    seed : int
        Random seed for reproducibility.
    isotropic : bool
        If True, use isotropic length-scales.
    Returns
    -------
    X : numpy.ndarray, shape (n, d)
        Input data points.
    y : numpy.ndarray, shape (n,)
        Output data points sampled from the GP prior.
    K : numpy.ndarray, shape (n, n)
        Kernel matrix used for sampling.
    ls_true : numpy.ndarray, shape (d,)
        True length-scales used in the kernel.
    M_true : numpy.ndarray, shape (d, d)
        True precision matrix used in the kernel.
    """
    rng = np.random.default_rng(seed)
    X = rng.uniform(-1, 1, size=(n, d))
    # Define Laplace kernel function
    ls_true = rng.uniform(0.3, 0.8, size=d) # Length-scales
    # if rotate:
    #     A, _ = np.linalg.qr(rng.standard_normal((d, d))) # Random orthogonal matrix to rotate the axes
    # else:
    #     A = np.eye(d)
    if isotropic:
        ls_true = np.ones(d) * ls_true.mean()
        print("Using isotropic length-scales:", ls_true)
    A, _ = np.linalg.qr(rng.standard_normal((d, d))) if rotate else (np.eye(d), None) # Random orthogonal matrix to rotate the axes, if rotate=True, else identity
    M_true = A.T @ np.diag(1/ls_true**2) @ A # Precision matrix M = A^T * diag(1/ls^2) * A, shape (d,d), diagonal if no rotation, else full and positive definite

    K = K_mah(X1=X, M=M_true, gamma=gamma, var=var) # Kernel matrix shape (n,n), K_ij = var * exp(-gamma * d_ij)
    # Sample from the GP prior
    L = cholesky_psd(K)
    f = L @ rng.standard_normal(n)
    y = f 
    return X, y, K, ls_true, M_true


def create_synth_joint(n=100, d=2, m_test=25, gamma=1.0, var=1.0, rotate=True, seed=0, force_zeros=None, kernel_type='MahalanobisLaplace', isotropic=False,low_rank=None):
    """
    Generate paired training and test datasets from GP prior with Mahalanobis kernel.
    
    Samples n training and m_test test points uniformly from [-1, 1]^d. Creates a random
    anisotropic Mahalanobis kernel by sampling per-dimension length-scales ls and optionally
    applying random rotation. Generates function values ftr ~ N(0, Ktr) and fte from the
    conditional distribution p(fte | ftr) to ensure consistency.
    It is possible to force zeros in the precision matrix M_true, which will be projected to SPD, 
    and to set low rank by setting some length-scales to very large values.

    Args:
        n (int): Number of training points (default: 100).
        d (int): Input dimensionality (default: 2).
        m_test (int): Number of test points (default: 25).
        gamma (float): Exponential scale for kernel (default: 1.0).
        var (float): Kernel amplitude multiplier (default: 1.0).
        rotate (bool): If True, apply random orthogonal rotation to M_true (default: True).
        seed (int): Random seed for reproducibility (default: 0).
        force_zeros (list of int, optional): Dimension indices to zero out in M_true.
        kernel_type (str): Kernel type: 'MahalanobisLaplace', 'Matern', or 'LaplaceSquared' (default: 'MahalanobisLaplace').
        isotropic (bool): If True, use isotropic length-scales (default: False).
        low_rank (list of int, optional): Dimension indices to set to very large length-scales.

    Returns:
        tuple: (Xtr, ytr, Xte, yte, M_true, mu_te, z_train, z_test).
            - Xtr: Training inputs (n, d).
            - ytr: Training targets sampled from ftr (n,).
            - Xte: Test inputs (m_test, d).
            - yte: Test targets sampled from fte (m_test,).
            - M_true: True precision matrix (d, d), SPD.
            - mu_te: Conditional mean at test points (m_test,).
            - z_train, z_test: Random noise used in sampling.
    
    Notes:
        - Length-scales sampled in [exp(log(0.2)), exp(log(2.0))] = [0.2, 2.0].
        - Uses Cholesky with jitter (1e-10) for numerical stability.
        - fte sampled from p(fte | ftr) ensuring same underlying function.
    """

    rng = np.random.default_rng(seed)
    # Generate random training and test inputs, both uniformly in [-1,1]^d
    Xtr = rng.uniform(-1, 1, size=(n, d))
    Xte = rng.uniform(-1, 1, size=(m_test, d))

    # generate random length-scales, between log 0.2 and log 2, for each dimension
    ls = np.exp(rng.uniform(np.log(0.2), np.log(2.0), size=d))

    if low_rank is not None:
        print("**************** Setting low rank in dimensions:", low_rank," ****************")
        # if it is not a list, raise error
        if not isinstance(low_rank, list):
            raise ValueError("low_rank must be a list of indices.")
        # set the indices in low_rank to zero in ls
        for idx in low_rank:
            ls[idx] = 1e4  # very large lengthscale to simulate zero variance along that dimension

    if isotropic:
        ls = np.ones(d) * ls.mean()

    A, _ = np.linalg.qr(rng.standard_normal((d, d))) if rotate else (np.eye(d), None) # Random orthogonal matrix to rotate the axes, if rotate=True, else identity
    M_true = A.T @ np.diag(1/(ls**2)) @ A # Precision matrix M = A^T * diag(1/ls^2) * A, shape (d,d), diagonal if no rotation, else full and positive definite

    if force_zeros is not None:
        print("=============== Forcing zeros in dimensions:", force_zeros," ===============")
        # if it is not a list, raise error
        if not isinstance(force_zeros, list):
            raise ValueError("force_zeros must be a list of indices.")
        
        for idx in force_zeros:
            M_true[idx, :] = 0.0
            M_true[:, idx] = 0.0
            
        M_true = project_to_spd(M_true)

    if kernel_type == 'MahalanobisLaplace':
        Ktr  = K_mah(X1=Xtr, X2=Xtr, M=M_true, gamma=gamma, var=var)
        Kte  = K_mah(X1=Xte, X2=Xte, M=M_true, gamma=gamma, var=var)
        Ktetr = K_mah(X1=Xte, X2=Xtr, M=M_true, gamma=gamma, var=var)
    elif kernel_type == 'Matern':
        Ktr  = K_matern(X1=Xtr, X2=Xtr, M_=M_true, gamma_=gamma, nu=1.5, var_=var, numpy_out=True)
        Kte  = K_matern(X1=Xte, X2=Xte, M_=M_true, gamma_=gamma, nu=1.5, var_=var, numpy_out=True)
        Ktetr = K_matern(X1=Xte, X2=Xtr, M_=M_true, gamma_=gamma, nu=1.5, var_=var, numpy_out=True)
    elif kernel_type == 'LaplaceSquared':
        Ktr  = K_mah(X1=Xtr, X2=Xtr, M=M_true, gamma=gamma, var=var, squared=True)
        Kte  = K_mah(X1=Xte, X2=Xte, M=M_true, gamma=gamma, var=var, squared=True)
        Ktetr = K_mah(X1=Xte, X2=Xtr, M=M_true, gamma=gamma, var=var, squared=True)

    
    L = cholesky_psd(Ktr + 1e-10*np.eye(n))
    z_train = rng.standard_normal(n)
    z_test = rng.standard_normal(m_test)
    ftr = L @ z_train # sample from the prior, shape (n,), ftr ~ N(0, Ktr), L is the Cholesky factor of Ktr and 

    # joint distribution of ftr and fte to sample fte from the same function 
    C = np.linalg.solve(Ktr, Ktetr.T)          # C = Ktr^{-1} * Ktetr^T, shape (n,m_test) 
    mu_te = (Ktetr @ np.linalg.solve(Ktr, ftr)) # mean of the conditional
    Cov_te = Kte - (Ktetr @ C) # covariance of the conditional, shape (m_test,m_test)
    Lte = cholesky_psd(Cov_te + 1e-10*np.eye(m_test)) # Cholesky of the covariance of the conditional
    fte = mu_te + Lte @ z_test # sample from the conditional, mean mu_te and covariance Cov_te

    # add small noise if desired
    sigma = 0.01
    ytr = ftr #+ sigma*rng.standard_normal(n)       # if you want to add noise
    yte = fte #+ sigma*rng.standard_normal(m_test)  # if you want to add noise

    return Xtr, ytr, Xte, yte, M_true, mu_te, z_train, z_test





def solve_spd(L, B):
    return np.linalg.solve(L.T, np.linalg.solve(L, B))


def compute_kl_divergence(X_train, X_test, M_true, gamma_true, M_mod, gamma_mod, ftr, sigma_true=0.0, sigma_mod=0.0):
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
    ftr : ndarray (n,)
        Function values at X_train sampled from the true GP.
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
    # Kernel true 
    Ktr_true  = K_mah(X_train, X_train, M_true, gamma_true, var=1)
    Kte_true  = K_mah(X_test,  X_test,  M_true, gamma_true, var=1)
    Ktetr_true= K_mah(X_test,  X_train, M_true, gamma_true, var=1)

    # Kernel computed with model parameters
    Ktr_mod   = K_mah(X_train, X_train, M_mod, gamma_mod, var=1)
    Kte_mod   = K_mah(X_test,  X_test,  M_mod, gamma_mod, var=1)
    Ktetr_mod = K_mah(X_test,  X_train, M_mod, gamma_mod, var=1)

    # Training matrix
    Ky_true = Ktr_true + (sigma_true**2 + 1e-10)*np.eye(len(X_train))
    Ky_mod  = Ktr_mod  + (sigma_mod**2  + 1e-10)*np.eye(len(X_train))

    # Cholesky and solves
    Ltr_true = cholesky_psd(Ky_true)
    Ltr_mod  = cholesky_psd(Ky_mod)

    alpha_true = solve_spd(Ltr_true, ftr)          # (Ky_true)^{-1} ftr
    alpha_mod  = solve_spd(Ltr_mod,  ftr)          # (Ky_mod)^{-1} ftr

    C_true = solve_spd(Ltr_true, Ktetr_true.T)     # (Ky_true)^{-1} K_*X^T
    C_mod  = solve_spd(Ltr_mod,  Ktetr_mod.T)      # (Ky_mod)^{-1}  K_*X^T

    mu_te     = Ktetr_true @ alpha_true
    mu_te_mod = Ktetr_mod  @ alpha_mod

    Cov_te     = Kte_true - Ktetr_true @ C_true
    Cov_te_mod = Kte_mod  - Ktetr_mod  @ C_mod

    # (optional) minimal stabilization on Cov_te(_mod)
    Cov_te     = 0.5*(Cov_te+Cov_te.T)
    Cov_te_mod = 0.5*(Cov_te_mod+Cov_te_mod.T)

    # KL: use Cholesky of Cov_te_mod
    L_mod  = cholesky_psd(Cov_te_mod + 1e-10*np.eye(X_test.shape[0]))
    L_true = cholesky_psd(Cov_te + 1e-10*np.eye(X_test.shape[0]))

    logdet_true = 2*np.sum(np.log(np.diag(L_true)))
    logdet_mod  = 2*np.sum(np.log(np.diag(L_mod)))

    trace_term = np.trace(solve_spd(L_mod, Cov_te))
    cov_term   = 0.5 * (trace_term - (logdet_true - logdet_mod) - X_test.shape[0])  # = 0.5 * D_logdet
    delta_mu   = (mu_te_mod - mu_te).reshape(-1,1)
    mean_term  = 0.5 * (delta_mu.T @ solve_spd(L_mod, delta_mu)).item()

    kl_total = cov_term + mean_term
    return kl_total, cov_term, mean_term


def toy_data(n=100, d=10, n_test=25, seed=0):
    """
    Generate synthetic data for regression using a simple deterministic function.
        The function is defined as y = (sum of the first 10 dimensions of x)^2, which creates a non-linear relationship between inputs and outputs.
    Parameters
    ----------
    n : int
        Number of training data points to generate (default: 100).
    d : int
        Dimensionality of the input space (default: 10).
    n_test : int    
        Number of test data points to generate (default: 25).
    seed : int  
        Random seed for reproducibility (default: 0).
    Returns 
    -------
    Xtr : numpy.ndarray, shape (n, d)
        Training input data points, uniformly sampled from [-1, 1]^d.
    ytr : numpy.ndarray, shape (n,) 
        Training output data points, computed as y = (sum of the first 10 dimensions of x)^2.
    Xte : numpy.ndarray, shape (n_test, d)  
        Test input data points, uniformly sampled from [-1, 1]^d.
    """

    rng = np.random.default_rng(seed)
    # Generate random training and test inputs, both uniformly in [-1,1]^d
    Xtr = rng.uniform(-1, 1, size=(n, d))
    Xte = rng.uniform(-1, 1, size=(n_test, d))
    # gerate the data as, y = (sum_0 to 5 x_i)^2
    ytr = np.sum(Xtr[:, :10], axis=1)**2
    yte = np.sum(Xte[:, :10], axis=1)**2
    return Xtr, ytr, Xte, yte


def toy_data_neg(n=100, d=10, seed=0, Xtr=None):
    """
    Generate synthetic data for regression using a simple deterministic function.
        The function is defined as y = (negative sum of the first 10 dimensions of x)^2, which creates a non-linear relationship between inputs and outputs.
        This is the same as toy_data but with a negative sign, to create a function with a maximum at the origin instead of a minimum, to test if the methods can capture this type of structure.
    Parameters
    ----------
    n : int
        Number of training data points to generate (default: 100).
    d : int
        Dimensionality of the input space (default: 10).
    n_test : int    
        Number of test data points to generate (default: 25).
    seed : int  
        Random seed for reproducibility (default: 0).
    Returns 
    -------
    Xtr : numpy.ndarray, shape (n, d)
        Training input data points, uniformly sampled from [-1, 1]^d.
    ytr : numpy.ndarray, shape (n,) 
        Training output data points, computed as y = (sum of the first 10 dimensions of x)^2.
    Xte : numpy.ndarray, shape (n_test, d)  
        Test input data points, uniformly sampled from [-1, 1]^d.
    """
    rng = np.random.default_rng(seed)
    # Generate random training and test inputs, both uniformly in [-1,1]^d
    if Xtr is None:
        Xtr = rng.uniform(-1, 1, size=(n, d))
    # gerate the data as, y = (sum_0 to 5 x_i)^2
    ytr = - np.sum(Xtr[:, :10], axis=1)**2
    return Xtr, ytr

def colville_neg(n=100, d=4, seed=0, Xtr=None, bounds=10):
    """
    Generate data using the negative Colville function, defined as:
    f(x) = - [100 * (x1^2 - x2)^2 + (x1 - 1)^2 + (x3 - 1)^2 + 90 * (x3^2 - x4)^2 + 10.1 * ((x2 - 1)^2 + (x4 - 1)^2) + 19.8 * (x2 - 1) * (x4 - 1)]
    where x = [x1, x2, x3, x4] and each xi is in the range [-bounds, bounds].
    Parameters:
    n : int
        Number of data points to generate.
    d : int
        Dimensionality of the input space (should be 4 for Colville function).
    seed : int
        Random seed for reproducibility.
    Xtr : numpy.ndarray, shape (n, d), optional
        If provided, use these input points instead of generating new ones.
    bounds : float
        The range for each dimension is [-bounds, bounds].
    Returns:    
    Xtr : numpy.ndarray, shape (n, d)
        Input data points.
    ytr : numpy.ndarray, shape (n,)
        Output data points evaluated using the negative Colville function.
    """
    if Xtr is None:
        rng = np.random.default_rng(seed)
        Xtr = rng.uniform(-bounds, bounds, size=(n, d))
    
    x1 = Xtr[:, 0]
    x2 = Xtr[:, 1]
    x3 = Xtr[:, 2]
    x4 = Xtr[:, 3]
    ytr = - (100 * (x1**2 - x2)**2 + (x1 - 1)**2 + (x3 - 1)**2 + 90 * (x3**2 - x4)**2 + 10.1 * ((x2 - 1)**2 + (x4 - 1)**2) + 19.8 * (x2 - 1) * (x4 - 1))
    return Xtr, ytr

def low_rank_deterministic(n=100, d=10, rank=3, sigma=1, seed=0, b=1, A=None, Xtr=None):
    """
    Generate data using a low-rank deterministic function defined as:
    f(x) = exp(-||Ax - c||^2 / (2 * sigma^2))
    where A is a (rank x d) matrix and c is a (rank,) vector.
    Parameters:
    n : int
        Number of data points to generate.
    d : int
        Dimensionality of the input space.
    rank : int
        Rank of the matrix A.
    sigma : float
        Scale parameter for the exponential function.
    seed : int
        Random seed for reproducibility.
    b : float
        Bound for input data generation in [-b, b].
    A : numpy.ndarray, shape (rank, d), optional
        If provided, use this matrix A instead of generating a new one.
    Xtr : numpy.ndarray, shape (n, d), optional
        If provided, use these input points instead of generating new ones.
    Returns:    
    Xtr : numpy.ndarray, shape (n, d)
        Input data points.
    ytr : numpy.ndarray, shape (n,)
        Output data points evaluated using the low-rank deterministic function.
    """
    if Xtr is None or A is None:
        rng = np.random.default_rng(seed)
    if Xtr is None:
        Xtr = rng.uniform(-b, b, size=(n, d))
    elif isinstance(Xtr, torch.Tensor):
        Xtr = Xtr.cpu().numpy()
    else:
        Xtr = np.asarray(Xtr, dtype=float)
        assert Xtr.shape[1] == d
    if A is None:
        generator = torch.Generator().manual_seed(seed)
        div = d - rank
        random_indices = torch.randperm(d, generator=generator)[:int(div)].tolist()
        ls = np.exp(rng.uniform(np.log(0.3), np.log(2.0), size=d))

        w = 1/(ls**2)
        w[random_indices] = 0
        A_rot, _ = np.linalg.qr(rng.standard_normal((d, d)))  # Random orthogonal matrix to rotate the axes, if rotate=True, else identity
        A = A_rot.T @ np.diag(w) @ A_rot 
    
    z = Xtr @ A.T
    z_norm = np.linalg.norm(z, axis=1) # l2 norm of each row
    ytr = np.exp(- (z_norm**2) / (2 * sigma**2))

    return Xtr, ytr

def low_rank_deterministic_test(n=100, d=10, rank=3, sigma=1, seed=0, b=1, A=None, Xtr=None,n_test=100):
    """
    Generate data using a low-rank deterministic function defined as:
    f(x) = exp(-||Ax - c||^2 / (2 * sigma^2))
    where A is a (rank x d) matrix and c is a (rank,) vector.
    Parameters:
    n : int
        Number of data points to generate.
    d : int
        Dimensionality of the input space.
    rank : int
        Rank of the matrix A.
    sigma : float
        Scale parameter for the exponential function.
    seed : int
        Random seed for reproducibility.
    b : float
        Bound for input data generation in [-b, b].
    A : numpy.ndarray, shape (rank, d), optional
        If provided, use this matrix A instead of generating a new one.
    Xtr : numpy.ndarray, shape (n, d), optional
        If provided, use these input points instead of generating new ones.
    Returns:    
    Xtr : numpy.ndarray, shape (n, d)
        Input data points.
    ytr : numpy.ndarray, shape (n,)
        Output data points evaluated using the low-rank deterministic function.
    """
    rng = np.random.default_rng(seed)
    if Xtr is None:
        Xtr = rng.uniform(-b, b, size=(n, d))
    elif isinstance(Xtr, torch.Tensor):
        Xtr = Xtr.cpu().numpy()
    else:
        Xtr = np.asarray(Xtr, dtype=float)
        assert Xtr.shape[1] == d
    if A is None:
        generator = torch.Generator().manual_seed(seed)
        div = d - rank
        random_indices = torch.randperm(d, generator=generator)[:int(div)].tolist()
        ls = np.exp(rng.uniform(np.log(0.3), np.log(2.0), size=d))

        w = 1/(ls**2)
        w[random_indices] = 0
        A_rot, _ = np.linalg.qr(rng.standard_normal((d, d)))  # Random orthogonal matrix to rotate the axes, if rotate=True, else identity
        A = A_rot.T @ np.diag(w) @ A_rot 
    
    z = Xtr @ A.T
    z_norm = np.linalg.norm(z, axis=1) # l2 norm of each row
    ytr = np.exp(- (z_norm**2) / (2 * sigma**2))

    X_test = rng.uniform(-b, b, size=(n_test, d))
    z_test = X_test @ A.T
    z_test_norm = np.linalg.norm(z_test, axis=1) # l2 norm of each row
    y_test = np.exp(- (z_test_norm**2) / (2 * sigma**2))

    return Xtr, ytr, X_test, y_test