import torch
from .synt_data import K_mah, K_matern

def project_to_spd(M, eps=None):
    """
    Project a symmetric matrix M to the nearest Symmetric Positive Definite (SPD) matrix.
    """
    # eigendecomp and clip eigenvalues
    # set it to double for numerical stability, then if needed convert back to original dtype
    original_dtype = M.dtype
    M = M.to(torch.double)
    w, U = torch.linalg.eigh((M + M.T)/2)
    if eps is None:
        # default eps
        eps = 1e-8 * max(w.max(), 1.0)
    w_clipped = torch.clamp(w, eps, None)  # ensure eigenvalues >= eps
    
    spd_M = U @ torch.diag(w_clipped) @ U.T
    spd_M = spd_M.to(original_dtype)
    return spd_M



class GPOracle:
    """
    GPOracle - Synthetic Gaussian Process oracle for generating ground-truth function samples.

    Generates deterministic GP samples using a fixed random seed (g_oracle) with a specified
    metric matrix M and kernel type. Used for benchmarking and testing metric learning algorithms
    by providing a ground-truth GP with known parameters.

    The oracle maintains a growing set of prior points (X_prior, y_prior) and can generate
    new function values at requested locations using exact GP posterior conditioning.

    Supported kernel types:
    - 'MahalanobisLaplace': k(x,x') = var * exp(-gamma * sqrt((x-x')^T M (x-x')))
    - 'LaplaceSquared': k(x,x') = var * exp(-gamma * (x-x')^T M (x-x'))
    - 'Matern': Matérn kernel (ν=1.5) with metric M

    Parameters
    ----------
    X_prior : torch.Tensor or None
        Initial prior points, shape (n_prior, d). If None, generates one random point.
    y_prior : torch.Tensor or None
        Function values at X_prior, shape (n_prior, 1). If None, samples from GP prior.
    g_oracle : torch.Generator
        Random generator with fixed seed for deterministic sampling.
    d : int
        Input dimensionality.
    gamma : float, default=1.0
        Kernel scale parameter.
    var : float, default=1.0
        Signal variance (kernel amplitude).
    M : torch.Tensor or None, default=None
        Metric matrix, shape (d, d). If None, generates random metric via _generate_M().
    rotate : bool, default=True
        If True and M is None, uses rotated (non-diagonal) metric; otherwise diagonal.
    x_low : float, default=-1.0
        Lower bound for input domain.
    x_up : float, default=1.0
        Upper bound for input domain.
    dtype : torch.dtype, default=torch.double
        Data type for computations (float64 for numerical stability).
    kernel : str, default='MahalanobisLaplace'
        Kernel type: 'MahalanobisLaplace', 'LaplaceSquared', or 'Matern'.
    device : str, default='cpu'
        Device for computations ('cpu' or 'cuda').
    force_zeros : list[int] or None, default=None
        Indices of M rows/columns to zero out (for testing irrelevant dimensions).
    isotropic : bool, default=False
        If True, uses isotropic metric (same lengthscale in all directions).
    low_rank : list[int] or None, default=None
        Indices with very large lengthscales (1e4) to simulate low-rank structure.

    Attributes
    ----------
    X_prior : torch.Tensor
        Current set of prior/observed points, shape (n, d).
    y_prior : torch.Tensor
        Function values at X_prior, shape (n, 1).
    M : torch.Tensor
        Metric matrix, shape (d, d).

    Methods
    -------
    add_point(x_new)
        Sample function values at new points using GP posterior conditioning.
    get_regret(n_grid=10000, max=True, true_idx=None)
        Compute best function value on a random grid (for regret calculation).

    Notes
    -----
    - Uses deterministic sampling via g_oracle for reproducibility.
    - Automatically adds jitter (1e-4 to 1e-6) for numerical stability.
    - Projects covariance matrices to SPD if needed.
    - For M generation: samples log-lengthscales uniformly in log-space [log(0.2), log(2.0)].
    - force_zeros sets M[idx,:] = M[:,idx] = 0 then projects to SPD.
    - low_rank sets lengthscales to 1e4 (effectively zero variance) for specified dimensions.

    Examples
    --------
    >>> g = torch.Generator().manual_seed(42)
    >>> oracle = GPOracle(None, None, g, d=5, gamma=1.0, var=1.0)
    >>> x_new = torch.randn(10, 5)
    >>> y_new = oracle.add_point(x_new)  # Sample at new locations
    >>> best_y = oracle.get_regret(n_grid=5000)  # Get best value on grid
    """
    def __init__(self, X_prior, y_prior, g_oracle,d, gamma=1.0, var=1.0, M=None,rotate=True, x_low=-1.0, x_up=1.0,dtype=torch.double, kernel='MahalanobisLaplace', device='cpu', force_zeros=None, isotropic=False,low_rank=None):
        self.X_prior = X_prior
        self.y_prior = y_prior
        self.d = d
        self.gamma = gamma
        self.var = var
        self.M = M
        self.g_oracle = g_oracle
        self.dtype = dtype
        self.kernel = kernel
        self.device = device
        self.x_u=x_up; self.x_l=x_low
        self.force_zeros = force_zeros  # Initialize force_zeros as None
        self.isotropic = isotropic
        self.low_rank = low_rank
        if self.M is None:
            self.M = self._generate_M(rotate=rotate)
        if X_prior is None or y_prior is None:
            self._initialize_prior()

    def _generate_M(self, rotate=True):
        """
        Generates a random metric matrix M based on lengthscales sampled uniformly
        in log-space between 0.2 and 2.0. If 'rotate' is True, applies a random rotation
        to create a full metric; otherwise, uses a diagonal metric. Can enforce isotropy,
        force zeros in specified dimensions, or simulate low-rank structure.

        1. Samples log-lengthscales uniformly in [log(0.2), log(2.0)].
        2. If 'isotropic' is True, sets all lengthscales to their mean.
        3. If 'low_rank' is provided, sets lengthscales at those indices to 1e4.
        4. Constructs M = A^T diag(1/ls^2) A where A is a random orthogonal matrix if 'rotate' is True.
        5. If 'force_zeros' is provided, zeros out specified rows/columns of M and projects to SPD. 
        --------------------------------------------------------------------------------

        Parameters
        ----------
        rotate : bool
            If True, applies a random rotation to create a full metric; otherwise diagonal.
        Returns
        -------
        M : torch.Tensor
            Generated metric matrix of shape (d, d).    
        """
        log_lengthscales = (torch.rand(self.d, generator=self.g_oracle, dtype=self.dtype, device=self.device) * (torch.log(torch.tensor(2.0, device=self.device)) - torch.log(torch.tensor(0.2, device=self.device)))) + torch.log(torch.tensor(0.2, device=self.device))
        ls = torch.exp(log_lengthscales)
        if self.low_rank is not None:
            print("************ lowering the rank ************")
            # if it is not a list, raise error
            if not isinstance(self.low_rank, list):
                raise ValueError("low_rank must be a list of indices.")
            # set the indices in low_rank to zero in ls
            for idx in self.low_rank:
                ls[idx] = 1e4  # very large lengthscale to simulate zero variance along that dimension

        if self.isotropic:
            ls = torch.ones(self.d, dtype=self.dtype, device=self.device) * ls.mean()
        A, _ = torch.linalg.qr(torch.randn(self.d, self.d, generator=self.g_oracle, dtype=self.dtype, device=self.device)) if rotate else torch.eye(self.d, dtype=self.dtype, device=self.device)
        M = A.T @ torch.diag(1/ls**2) @ A

        if self.force_zeros is not None:
            print("---------- forcing zeros ----------")
            # if it is not a list, raise error
            if not isinstance(self.force_zeros, list):
                raise ValueError("force_zeros must be a list of indices.")
            
            for idx in self.force_zeros:
                M[idx, :] = 0.0
                M[:, idx] = 0.0    
            M = project_to_spd(M)

        return M

    def _initialize_prior(self):
        """
        Initialize the oracle with a single random prior point and its sampled function value.
        
        Generates one random point uniformly in [x_low, x_up]^d, computes its prior covariance
        using the specified kernel and metric M, then samples a function value from the GP prior
        using Cholesky decomposition: y = L @ z where z ~ N(0, I).
        
        This method is automatically called during __init__ if X_prior or y_prior is None.
        
        Returns
        -------
        tuple : (x_pr, y_pr)
            x_pr : torch.Tensor
                Initial prior point, shape (1, d).
            y_pr : torch.Tensor
                Sampled function value at x_pr, shape (1, 1).
        
        Side Effects
        ------------
        Sets self.X_prior and self.y_prior to the generated point and value.
        
        Notes
        -----
        - Samples x uniformly in [x_low, x_up]^d using g_oracle for determinism.
        - Adds jitter (1e-10) to prior covariance for numerical stability.
        - Uses _cholesky_psd() for robust Cholesky decomposition.
        - The sampled value is drawn from N(0, K(x_pr, x_pr)) where K is the specified kernel.
        """
        x_pr = (torch.rand(1, self.d, generator=self.g_oracle, dtype=self.dtype, device=self.device) * (self.x_u - self.x_l)) + self.x_l
        if self.kernel == 'MahalanobisLaplace':
            Kpr = K_mah(x_pr, x_pr, M=self.M, gamma=self.gamma, var=self.var, numpy_out=False, squared=False).to(dtype=self.dtype, device=self.device)
        elif self.kernel == 'LaplaceSquared':
            Kpr = K_mah(x_pr, x_pr, M=self.M, gamma=self.gamma, var=self.var, numpy_out=False, squared=True).to(dtype=self.dtype, device=self.device)
        elif self.kernel == 'Matern':
            Kpr = K_matern(x_pr, x_pr, M_=self.M, nu=1.5, var_=self.var, gamma_=self.gamma, numpy_out=False).to(dtype=self.dtype, device=self.device)
        else:
            raise ValueError("Unsupported kernel type.")
        
        z_pr = torch.randn(1, 1, generator=self.g_oracle, dtype=self.dtype, device=self.device)
        Lpr = self._cholesky_psd(Kpr + 1e-10 * torch.eye(1, dtype=self.dtype, device=self.device))
        y_pr = Lpr @ z_pr


        self.X_prior = x_pr
        self.y_prior = y_pr
        return x_pr, y_pr
    
    def add_point(self, x_new):
        """
        Sample function values at new points using GP posterior conditioning.
        
        Computes GP posterior mean and covariance given current observations (X_prior, y_prior),
        then samples y_new using g_oracle. Appends (x_new, y_new) to the oracle's dataset.
        
        Parameters
        ----------
        x_new : torch.Tensor
            New query points, shape (n_new, d).
        
        Returns
        -------
        y_new : torch.Tensor
            Sampled function values, shape (n_new, 1).
        
        Notes
        -----
        - Updates self.X_prior and self.y_prior with new points/values.
        - Adds jitter (1e-4 for solves, 1e-6 for Cholesky) for numerical stability.
        - Projects posterior covariance to SPD if eigenvalues < -1e-4.
        - Uses g_oracle for deterministic sampling (reproducible across runs).
        """
        x_new = x_new.to(device=self.device, dtype=self.dtype)
        if self.kernel == 'MahalanobisLaplace':
            K_pr = K_mah(self.X_prior, self.X_prior, M=self.M, gamma=self.gamma, var=self.var, numpy_out=False, squared=False).to(dtype=self.dtype, device=self.device)
            K_po = K_mah(x_new, x_new, M=self.M, gamma=self.gamma, var=self.var, numpy_out=False, squared=False).to(dtype=self.dtype, device=self.device)
            K_popr = K_mah(x_new, self.X_prior, M=self.M, gamma=self.gamma, var=self.var, numpy_out=False, squared=False).to(dtype=self.dtype, device=self.device)
        elif self.kernel == 'LaplaceSquared':
            K_pr = K_mah(self.X_prior, self.X_prior, M=self.M, gamma=self.gamma, var=self.var, numpy_out=False, squared=True).to(dtype=self.dtype, device=self.device)
            K_po = K_mah(x_new, x_new, M=self.M, gamma=self.gamma, var=self.var, numpy_out=False, squared=True).to(dtype=self.dtype, device=self.device)
            K_popr = K_mah(x_new, self.X_prior, M=self.M, gamma=self.gamma, var=self.var, numpy_out=False, squared=True).to(dtype=self.dtype, device=self.device)
        elif self.kernel == 'Matern':   
            K_pr = K_matern(self.X_prior, self.X_prior, M_=self.M, nu=1.5, var_=self.var, gamma_=self.gamma, numpy_out=False).to(dtype=self.dtype, device=self.device)
            K_po = K_matern(x_new, x_new, M_=self.M, nu=1.5, var_=self.var, gamma_=self.gamma, numpy_out=False).to(dtype=self.dtype, device=self.device)
            K_popr = K_matern(x_new, self.X_prior, M_=self.M, nu=1.5, var_=self.var, gamma_=self.gamma, numpy_out=False).to(dtype=self.dtype, device=self.device)
        z_po = torch.randn(x_new.shape[0], 1, generator=self.g_oracle, dtype=self.dtype, device=self.device)

        C = torch.linalg.solve(K_pr + 1e-4 * torch.eye(K_pr.shape[0], dtype=self.dtype, device=self.device), K_popr.T) # stabilized solve, smaller jitter
        mu_po = (K_popr @ torch.linalg.solve(K_pr + 1e-4 * torch.eye(K_pr.shape[0], dtype=self.dtype, device=self.device), self.y_prior))
        Cov_po = K_po - (K_popr @ C); Cov_po = (Cov_po + Cov_po.T) / 2  # ensure symmetry
        # check if Cov_po is PSD
        eigs = torch.linalg.eigvalsh(Cov_po)
        if torch.min(eigs) < -1e-4:
            Cov_po = project_to_spd(Cov_po, eps=1e-4)
            # ensure symmetry
            Cov_po = 0.5 * (Cov_po + Cov_po.T)
            
        Lpo = self._cholesky_psd(Cov_po + 1e-6 * torch.eye(x_new.shape[0], dtype=self.dtype, device=self.device))
        y_new = mu_po + Lpo @ z_po ; y_new = y_new.to(dtype=self.dtype, device=self.device)
        self.X_prior = torch.cat([self.X_prior, x_new], dim=0)
        self.y_prior = torch.cat([self.y_prior, y_new], dim=0)
        return y_new
    
    def _cholesky_psd(self, K, jitter=1e-6, max_tries=3):
        """Compute the Cholesky decomposition of a positive semi-definite matrix K.
        If K is not positive definite, add jitter to the diagonal until it is.
        """
        # K = K.to(dtype=torch.float32, device=self.device)
        K = 0.5 * (K + K.T)
        for _ in range(max_tries):
            try:
                cho = torch.linalg.cholesky(K + jitter*torch.eye(len(K), dtype=K.dtype, device=K.device))
                cho = cho.to(dtype=self.dtype, device=self.device)
                return cho
            except RuntimeError:
                jitter *= 10.0
        raise RuntimeError("K is not positive definite even after adding jitter.")
    
    def get_regret(self, n_grid=10000, max=True, true_idx=None):
        """
        Compute the best function value on a random grid for regret calculation.
        
        Samples function values on n_grid random points using GP posterior conditioning,
        then returns the maximum (or minimum) value found across the grid and observed points.
        
        Parameters
        ----------
        n_grid : int, default=10000
            Number of random grid points to sample.
        max : bool, default=True
            If True, returns maximum value; if False, returns minimum.
        true_idx : list[int] or None, default=None
            If provided, only varies these dimensions; others set to ~0 (1e-6).
        
        Returns
        -------
        best_y : torch.Tensor
            Best function value found (scalar).
        
        Notes
        -----
        - Samples grid points uniformly in [x_low, x_up]^d using g_oracle.
        - Includes all observed points (y_prior) in the comparison.
        - Uses float64 for covariance computation (numerical stability).
        - Projects to SPD if covariance eigenvalues < -1e-4.
        - Useful for computing simple regret in optimization benchmarks.
        """
        # if true_idx is provided, only vary those dimensions, others set to zero
        if true_idx is not None:
            x_grid = torch.zeros(n_grid, self.d, dtype=self.dtype, device=self.device) + 1e-6
            x_grid[:, true_idx] = torch.rand(n_grid, len(true_idx), generator=self.g_oracle, dtype=self.dtype, device=self.device) * (self.x_u - self.x_l) + self.x_l
        else:
            x_grid = torch.rand(n_grid, self.d, generator=self.g_oracle, dtype=self.dtype, device=self.device) * (self.x_u - self.x_l) + self.x_l
            
        if self.kernel == 'MahalanobisLaplace':
            K_grid = K_mah(x_grid, x_grid, M=self.M, gamma=self.gamma, var=self.var, numpy_out=False, squared=False).to(dtype=self.dtype, device=self.device)
            K_prior = K_mah(self.X_prior, self.X_prior, M=self.M, gamma=self.gamma, var=self.var, numpy_out=False, squared=False).to(dtype=self.dtype, device=self.device)
            K_grid_prior = K_mah(x_grid, self.X_prior, M=self.M, gamma=self.gamma, var=self.var, numpy_out=False, squared=False).to(dtype=self.dtype, device=self.device)
        elif self.kernel == 'LaplaceSquared':
            K_grid = K_mah(x_grid, x_grid, M=self.M, gamma=self.gamma, var=self.var, numpy_out=False, squared=True).to(dtype=self.dtype, device=self.device)
            K_prior = K_mah(self.X_prior, self.X_prior, M=self.M, gamma=self.gamma, var=self.var, numpy_out=False, squared=True).to(dtype=self.dtype, device=self.device)
            K_grid_prior = K_mah(x_grid, self.X_prior, M=self.M, gamma=self.gamma, var=self.var, numpy_out=False, squared=True).to(dtype=self.dtype, device=self.device)
        elif self.kernel == 'Matern':   
            K_grid = K_matern(x_grid, x_grid, M_=self.M, nu=1.5, var_=self.var, gamma_=self.gamma, numpy_out=False).to(dtype=self.dtype, device=self.device)
            K_prior = K_matern(self.X_prior, self.X_prior, M_=self.M, nu=1.5, var_=self.var, gamma_=self.gamma, numpy_out=False).to(dtype=self.dtype, device=self.device)
            K_grid_prior = K_matern(x_grid, self.X_prior, M_=self.M, nu=1.5, var_=self.var, gamma_=self.gamma, numpy_out=False).to(dtype=self.dtype, device=self.device)

        C = torch.linalg.solve(K_prior + 1e-4 * torch.eye(K_prior.shape[0], dtype=self.dtype, device=self.device), K_grid_prior.T) # stabilized solve, smaller jitter
        mu_grid = (K_grid_prior @ torch.linalg.solve(K_prior + 1e-4 * torch.eye(K_prior.shape[0], dtype=self.dtype, device=self.device), self.y_prior))
        Cov_grid = K_grid - (K_grid_prior @ C)
        # set cov grid to float64 for numerical stability, then back to original dtype
        Cov_grid = Cov_grid.to(torch.double)
        eigs = torch.linalg.eigvalsh(Cov_grid)
        if torch.min(eigs) < -1e-4:
            Cov_grid = project_to_spd(Cov_grid, eps=1e-4)
            # ensure symmetry
            Cov_grid = 0.5 * (Cov_grid + Cov_grid.T)
        L_grid = self._cholesky_psd(Cov_grid + 1e-5 * torch.eye(n_grid, dtype=torch.double, device=self.device))
        L_grid = L_grid.to(dtype=self.dtype, device=self.device); Cov_grid = Cov_grid.to(dtype=self.dtype, device=self.device)
        z_grid = torch.randn(n_grid, 1, generator=self.g_oracle, dtype=self.dtype, device=self.device)
        y_grid = mu_grid + L_grid @ z_grid
        # add to y_grid the value of y prior
        y_grid = torch.cat([y_grid, self.y_prior])
        if max:
            best_y = torch.max(y_grid)
        else:
            best_y = torch.min(y_grid)

        return best_y

class IncrementalGPOracle(GPOracle):
    """
    GPOracle with an incremental Cholesky factor of the prior kernel matrix (same model, O(n^2) per query).

    GPOracle.add_point rebuilds K(X, X) and solves two n x n systems at every query (O(n^3) per point, O(N^4) for N
    points). Here the Cholesky factor L of K(X, X) + 1e-4 I and v = L^{-1} y are kept and extended by one row per new
    point (rows kept in a small block and merged every BLOCK points, so that the big solve is on a contiguous matrix):  l = L^{-1} k(X, x),  lambda = sqrt(k(x, x) + 1e-4 - l^T l),  L_new = [[L, 0], [l^T, lambda]],
            v_new = [v, (y - l^T v) / lambda].
    The posterior at x is mean = l^T v, variance = k(x, x) - l^T l (the same jitters as GPOracle: 1e-4 in the solves,
    1e-6 + 1e-6 on the posterior variance) and the same random draws (g_oracle), so the sample path is the same in
    distribution and, up to round-off (float64 here, float32 LU in GPOracle), the same values for the same queries.
    Only single-point queries use the incremental path (BO adds one point at a time); batches fall back to GPOracle.
    """

    def _k(self, A, B):
        A = A.to(dtype=self.dtype, device=self.device)
        B = B.to(dtype=self.dtype, device=self.device)
        if self.kernel == 'MahalanobisLaplace':
            K = K_mah(A, B, M=self.M, gamma=self.gamma, var=self.var, numpy_out=False, squared=False)
        elif self.kernel == 'LaplaceSquared':
            K = K_mah(A, B, M=self.M, gamma=self.gamma, var=self.var, numpy_out=False, squared=True)
        else:
            # Same kernel as K_matern (Matern 3/2 on x sqrt(M), lengthscale 1, gamma not used), but in float64 and with
            # direct distances: K_matern works in float32 with GPyTorch's ||x||^2 + ||y||^2 - 2 x.y distance, whose
            # round-off on close points (BO queries cluster) is above the 1e-4 jitter and broke the incremental factor
            # (y -> 1e6 / NaN, gp_sample Matern d=10, 2026-12-15).
            if getattr(self, "_sqrtM64", None) is None:
                M64 = self.M.to(dtype=torch.float64, device=self.device)
                w, V = torch.linalg.eigh((M64 + M64.T) / 2)
                self._sqrtM64 = V @ torch.diag(torch.sqrt(torch.clamp(w, min=1e-8))) @ V.T
            A64 = A.to(torch.float64) @ self._sqrtM64.T
            B64 = B.to(torch.float64) @ self._sqrtM64.T
            r = torch.cdist(A64, B64, compute_mode="donot_use_mm_for_euclid_dist")
            s3r = (3.0 ** 0.5) * r
            K = float(self.var) * (1.0 + s3r) * torch.exp(-s3r)
        return K.to(dtype=torch.float64, device=self.device)

    BLOCK = 64  # new rows kept in a small block, merged into the contiguous factor every BLOCK points

    def _refactor(self):
        """Full factorisation of the current data (start, or after a batch query)."""
        n = self.X_prior.shape[0]
        K = self._k(self.X_prior, self.X_prior) + 1e-4 * torch.eye(n, dtype=torch.float64, device=self.device)
        self._L0 = torch.linalg.cholesky(K)                       # contiguous factor of the first n0 points
        self._R = torch.zeros(self.BLOCK, n, dtype=torch.float64, device=self.device)        # new rows, first n0 cols
        self._Lb = torch.zeros(self.BLOCK, self.BLOCK, dtype=torch.float64, device=self.device)  # new rows, block part
        self._m = 0
        y = self.y_prior.to(torch.float64).reshape(-1, 1)
        self._v = torch.linalg.solve_triangular(self._L0, y, upper=False).squeeze(1)
        self._n = n

    def _merge(self):
        """L0 <- [[L0, 0], [R, Lb]] (one O(n^2) copy every BLOCK points)."""
        n0, m = self._L0.shape[0], self._m
        L = torch.zeros(n0 + m, n0 + m, dtype=torch.float64, device=self.device)
        L[:n0, :n0] = self._L0
        L[n0:, :n0] = self._R[:m]
        L[n0:, n0:] = self._Lb[:m, :m]
        self._L0 = L
        self._R = torch.zeros(self.BLOCK, n0 + m, dtype=torch.float64, device=self.device)
        self._Lb.zero_()
        self._m = 0

    def add_point(self, x_new):
        x_new = x_new.to(device=self.device, dtype=self.dtype)
        if x_new.shape[0] != 1:
            y_new = super().add_point(x_new)
            self._refactor()
            return y_new
        if getattr(self, "_n", None) != self.X_prior.shape[0]:
            self._refactor()
        n0, m = self._L0.shape[0], self._m
        k_po = self._k(x_new, x_new)[0, 0]
        k_pr = self._k(self.X_prior, x_new)                        # (n0 + m, 1)
        z_po = torch.randn(1, 1, generator=self.g_oracle, dtype=self.dtype, device=self.device)  # same draw as GPOracle
        l0 = torch.linalg.solve_triangular(self._L0, k_pr[:n0], upper=False).squeeze(1)       # O(n^2)
        if m:
            rhs = k_pr[n0:, 0] - self._R[:m] @ l0
            lb = torch.linalg.solve_triangular(self._Lb[:m, :m], rhs.unsqueeze(1), upper=False).squeeze(1)
        else:
            lb = l0.new_zeros(0)
        l = torch.cat([l0, lb])
        ll = l @ l
        mu = l @ self._v
        var = k_po - ll
        if var < -1e-4:                                           # GPOracle: project_to_spd(Cov, eps=1e-4)
            var = torch.tensor(1e-4, dtype=torch.float64, device=self.device)
        sd = torch.sqrt(torch.clamp(var + 2e-6, min=0.0))         # GPOracle: Cholesky of Cov + 1e-6 (+ 1e-6 jitter)
        y_new = (mu + sd * z_po.to(torch.float64)).reshape(1, 1).to(dtype=self.dtype)
        # extend the factor of K + 1e-4 I with the new point: new row [l0, lb, lam]
        # lam^2 = posterior variance + 1e-4 >= 1e-4 in exact arithmetic: floor at 1e-4 against round-off
        lam = torch.sqrt(torch.clamp(k_po + 1e-4 - ll, min=1e-4))
        self._R[m] = l0
        self._Lb[m, :m] = lb
        self._Lb[m, m] = lam
        self._v = torch.cat([self._v, ((y_new.to(torch.float64)[0, 0] - l @ self._v) / lam).reshape(1)])
        self._m = m + 1
        self._n = self._n + 1
        if self._m == self.BLOCK:
            self._merge()
        self.X_prior = torch.cat([self.X_prior, x_new], dim=0)
        self.y_prior = torch.cat([self.y_prior, y_new], dim=0)
        return y_new