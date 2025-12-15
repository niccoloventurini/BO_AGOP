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
    def __init__(self, X_prior, y_prior, g_oracle,d, gamma=1.0, var=1.0, M=None,rotate=True, x_low=-1.0, x_up=1.0,dtype=torch.double, kernel='MahalanobisLaplace', device='cpu', force_zeros=None, isotropic=False):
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
        if self.M is None:
            self.M = self._generate_M(rotate=rotate)
        if X_prior is None or y_prior is None:
            self._initialize_prior()

    def _generate_M(self, rotate=True):
        log_lengthscales = (torch.rand(self.d, generator=self.g_oracle, dtype=self.dtype, device=self.device) * (torch.log(torch.tensor(2.0, device=self.device)) - torch.log(torch.tensor(0.2, device=self.device)))) + torch.log(torch.tensor(0.2, device=self.device))
        ls = torch.exp(log_lengthscales)
        if self.isotropic:
            ls = torch.ones(self.d, dtype=self.dtype, device=self.device) * ls.mean()
        A, _ = torch.qr(torch.randn(self.d, self.d, generator=self.g_oracle, dtype=self.dtype, device=self.device)) if rotate else torch.eye(self.d, dtype=self.dtype, device=self.device)
        M = A.T @ torch.diag(1/ls**2) @ A

        if self.force_zeros is not None:
            # if it is not a list, raise error
            if not isinstance(self.force_zeros, list):
                raise ValueError("force_zeros must be a list of indices.")
            
            for idx in self.force_zeros:
                M[idx, :] = 0.0
                M[:, idx] = 0.0    
            M = project_to_spd(M)

        return M

    def _initialize_prior(self):
        x_pr = (torch.rand(1, self.d, generator=self.g_oracle, dtype=self.dtype, device=self.device) * (self.x_u - self.x_l)) + self.x_l
        if self.kernel == 'MahalanobisLaplace':
            Kpr = K_mah(x_pr, x_pr, M=self.M, gamma=self.gamma, var=self.var, numpy_out=False).to(dtype=self.dtype, device=self.device)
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
        x_new = x_new.to(device=self.device, dtype=self.dtype)
        if self.kernel == 'MahalanobisLaplace':
            K_pr = K_mah(self.X_prior, self.X_prior, M=self.M, gamma=self.gamma, var=self.var, numpy_out=False).to(dtype=self.dtype, device=self.device)
            K_po = K_mah(x_new, x_new, M=self.M, gamma=self.gamma, var=self.var, numpy_out=False).to(dtype=self.dtype, device=self.device)
            K_popr = K_mah(x_new, self.X_prior, M=self.M, gamma=self.gamma, var=self.var, numpy_out=False).to(dtype=self.dtype, device=self.device)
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
        # if true_idx is provided, only vary those dimensions, others set to zero
        if true_idx is not None:
            x_grid = torch.zeros(n_grid, self.d, dtype=self.dtype, device=self.device) + 1e-6
            x_grid[:, true_idx] = torch.rand(n_grid, len(true_idx), generator=self.g_oracle, dtype=self.dtype, device=self.device) * (self.x_u - self.x_l) + self.x_l
        else:
            x_grid = torch.rand(n_grid, self.d, generator=self.g_oracle, dtype=self.dtype, device=self.device) * (self.x_u - self.x_l) + self.x_l
            
        if self.kernel == 'MahalanobisLaplace':
            K_grid = K_mah(x_grid, x_grid, M=self.M, gamma=self.gamma, var=self.var, numpy_out=False).to(dtype=self.dtype, device=self.device)
            K_prior = K_mah(self.X_prior, self.X_prior, M=self.M, gamma=self.gamma, var=self.var, numpy_out=False).to(dtype=self.dtype, device=self.device)
            K_grid_prior = K_mah(x_grid, self.X_prior, M=self.M, gamma=self.gamma, var=self.var, numpy_out=False).to(dtype=self.dtype, device=self.device)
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