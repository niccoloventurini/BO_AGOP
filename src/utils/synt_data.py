import numpy as np
from scipy.spatial.distance import cdist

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
    dist = cdist(X1, X2, metric='mahalanobis', VI=M)
    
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

def create_synthetic_data(n=100, d=2, gamma=1.0, var=1.0, rotate=False, seed=0):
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
    A, _ = np.linalg.qr(rng.standard_normal((d, d))) if rotate else (np.eye(d), None) # Random orthogonal matrix to rotate the axes, if rotate=True, else identity
    M_true = A.T @ np.diag(1/ls_true**2) @ A # Precision matrix M = A^T * diag(1/ls^2) * A, shape (d,d), diagonal if no rotation, else full and positive definite

    K = K_mah(X1=X, M=M_true, gamma=gamma, var=var) # Kernel matrix shape (n,n), K_ij = var * exp(-gamma * d_ij)
    # Sample from the GP prior
    L = cholesky_psd(K)
    f = L @ rng.standard_normal(n)
    y = f 
    return X, y, K, ls_true, M_true


def create_synth_joint(n=100, d=2, m_test=25, gamma=1.0, var=1.0, rotate=False, seed=0):
    """
    Generate paired training and test datasets sampled from a Gaussian process prior
    using the Mahalanobis kernel.

    This routine builds a random anisotropic Mahalanobis kernel by sampling per-dimension
    length-scales and (optionally) applying a random orthogonal rotation to create a full
    precision matrix M_true. Training and test inputs are drawn uniformly from [-1, 1]^d.
    The function computes kernel matrices Ktr, Kte and cross-covariance Ktetr via K_mah,
    samples ftr ~ N(0, Ktr) using a numerically-stabilised Cholesky, and then samples fte
    from the conditional distribution p(fte | ftr) with mean Ktetr Ktr^{-1} ftr and covariance
    Kte - Ktetr Ktr^{-1} Ktetr^T (again with jitter added for stability).

    Parameters
    ----------
    n : int
        Number of training points.
    d : int
        Input dimension.
    m_test : int
        Number of test points.
    gamma : float
        Exponential scale used by the Mahalanobis kernel.
    var : float
        Amplitude multiplier of the kernel.
    rotate : bool
        If True, apply a random orthogonal rotation to produce a full precision matrix.
    seed : int
        Random seed for reproducibility.

    Returns
    -------
    Xtr : numpy.ndarray, shape (n, d)
        Training input locations.
    ytr : numpy.ndarray, shape (n,)
        Training targets sampled from the GP prior (ftr).
    Xte : numpy.ndarray, shape (m_test, d)
        Test input locations.
    yte : numpy.ndarray, shape (m_test,)
        Test targets sampled from the same GP function (fte).
    M_true : numpy.ndarray, shape (d, d)
        True precision (inverse covariance) matrix used to define the Mahalanobis metric.
    """

    rng = np.random.default_rng(seed)
    # Generate random training and test inputs, both uniformly in [-1,1]^d
    Xtr = rng.uniform(-1, 1, size=(n, d))
    Xte = rng.uniform(-1, 1, size=(m_test, d))

    # generate random length-scales, between log 0.2 and log 2, for each dimension
    ls = np.exp(rng.uniform(np.log(0.2), np.log(2.0), size=d))

    A, _ = np.linalg.qr(rng.standard_normal((d, d))) if rotate else (np.eye(d), None) # Random orthogonal matrix to rotate the axes, if rotate=True, else identity
    M_true = A.T @ np.diag(1/(ls**2)) @ A # Precision matrix M = A^T * diag(1/ls^2) * A, shape (d,d), diagonal if no rotation, else full and positive definite

    Ktr  = K_mah(X1=Xtr, X2=Xtr, M=M_true, gamma=gamma, var=var)
    Kte  = K_mah(X1=Xte, X2=Xte, M=M_true, gamma=gamma, var=var)
    Ktetr = K_mah(X1=Xte, X2=Xtr, M=M_true, gamma=gamma, var=var)

    
    L = cholesky_psd(Ktr + 1e-10*np.eye(n))
    ftr = L @ rng.standard_normal(n) # sample from the prior, shape (n,), ftr ~ N(0, Ktr), L is the Cholesky factor of Ktr and 

    # joint distribution of ftr and fte to sample fte from the same function 
    C = np.linalg.solve(Ktr, Ktetr.T)          # C = Ktr^{-1} * Ktetr^T, shape (n,m_test) 
    mu_te = (Ktetr @ np.linalg.solve(Ktr, ftr)) # mean of the conditional
    Cov_te = Kte - (Ktetr @ C) # covariance of the conditional
    Lte = cholesky_psd(Cov_te + 1e-10*np.eye(m_test))
    fte = mu_te + Lte @ rng.standard_normal(m_test) # sample from the conditional, mean mu_te and covariance Cov_te

    ytr = ftr #+ sigma*rng.standard_normal(n)       # if you want to add noise
    yte = fte #+ sigma*rng.standard_normal(m_test)  # if you want to add noise

    return Xtr, ytr, Xte, yte, M_true
