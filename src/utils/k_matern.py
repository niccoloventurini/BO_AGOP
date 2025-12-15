import math
import gpytorch
import torch
import numpy as np

def softplus_inv(y):
    return math.log(math.exp(y) - 1.0)

def sqrtm_psd(A): 
    dtype = torch.double
    A = A.to(dtype)
    w, V = torch.linalg.eigh((A + A.T)/2)
    w = torch.clamp(w, min=1e-8)
    sqrt_A = V @ torch.diag(torch.sqrt(w)) @ V.T
    return sqrt_A.to(torch.float32)

def K_matern(X1, X2, M_, gamma_, var_ =1.0, nu=1.5, numpy_out=False):
    
    # check if M, gamma x and y are torch tensors
    dtype = torch.float32
    # dtype = torch.float64
    if not isinstance(M_, torch.Tensor):
        device = X1.device if isinstance(X1, torch.Tensor) else 'cuda' if torch.cuda.is_available() else 'cpu'
        M_ = torch.tensor(M_, dtype=dtype, device=device)
    elif M_.dtype != dtype:
        M_ = M_.to(dtype)
    else:
        device = M_.device
    if not isinstance(X1, torch.Tensor):
        device = M_.device
        X1 = torch.tensor(X1, dtype=dtype, device=device)
    elif X1.dtype != dtype:
        X1 = X1.to(dtype)
    if not isinstance(X2, torch.Tensor):
        device = M_.device
        X2 = torch.tensor(X2, dtype=dtype, device=device)
    elif X2.dtype != dtype:
        X2 = X2.to(dtype)

    sqrt_M = sqrtm_psd(M_) # compute square root of M
    base_kernel = gpytorch.kernels.MaternKernel(nu=nu) # define base Matern kernel

    # gamma (Laplace) -> ell (Matern)
    # ell circa sqrt(2ν) / gamma
    gamma_t = torch.tensor(gamma_, dtype=dtype)
    ell = torch.sqrt(torch.tensor(2.0 * nu, dtype=dtype)) / gamma_t

    base_kernel.lengthscale = ell.to(device)
    
    covar_module = gpytorch.kernels.ScaleKernel(base_kernel) # define scaled kernel
    device = M_.device
    covar_module = covar_module.to(device)
    covar_module.outputscale = torch.tensor(var_, dtype=dtype, device=device) # set output scale

    X1_t = X1 @ sqrt_M.T
    X2_t = X2 @ sqrt_M.T

    with torch.no_grad():
        K = covar_module(X1_t, X2_t).to_dense()

    if numpy_out: # return numpy array
        # K = torch.tensor(K, device='cpu').numpy()
        K = K.cpu().numpy()
        return K
    else: # return torch tensor
        return K