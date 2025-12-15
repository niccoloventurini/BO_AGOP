from utils import RFM, kernel_alignment_yy_centered, K_mah
import numpy as np
from scipy.spatial.distance import cdist
from tqdm import trange
from utils.RFM_class import train_gp_ARD
import torch
from tqdm import trange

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


def gradient_wrt_X_kern(X, alpha, M_, gamma=1.0, eps=1e-12, K_train=None, norm_control=False):
    """
    Compute ∂/∂X of f(X) = sum_i alpha[i] * K_M(X[i], X[j]) for all j (Mahalanobis kernel).
    Returns an array G of shape (n, d) with the gradient for each X[j].
    """
    M_ = 0.5 * (M_ + M_.T) # ensure symmetry

    r = cdist(X, X, metric='mahalanobis', VI=M_)
    # r = np.maximum(r, eps)  # Avoid division by zero

    r = np.where(r < 1e-4, np.zeros(1, dtype=np.float64), r) # avoid division by zero

    # K_train = K_mah(X, M_, gamma=gamma, var=1.0)
    if K_train is None:
        z = X.copy()
        K_train = K_mah(X1=X, X2=z, M=M_, gamma=gamma, var=1.0)


    K_grad = K_train / r  # shape (n,n), elementwise division
    K_grad[K_grad == float("inf")] = 0.0 # replace inf with 0
    K_grad[K_grad == float("-inf")] = 0.0 # replace -inf with 0

    XM = X @ M_  # shape (n,d)

    aKX = (alpha[None, :, None] * K_grad[:, :, None] * XM[None, :, :]).sum(axis=1) # shape (n,n,d)
    coeff = (alpha[None, :] * K_grad).sum(axis=1)  # shape (n,)
    aKz = coeff[:, None] * XM  # shape (n,d)
    G = (aKX - aKz) * (-gamma)  # shape (n,d)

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




# In this tmp file we are going to try to select return the kernel based on "alignf" so a convex combination of base kernels 
# computed thanks to the alignment of the kernel of each iteration with the target kernel (y_train y_train^T). We will determine the mixture weights jointly
# by seeking to maximize the alignment between the convex combination kernel and the target kernel.


def train_rfm_alignf(T, X_train, y_train, K_true=None, gamma=1.0, eps=1e-12, lam=1e-3,
              X_val=None, y_val=None, norm_control=False, baseline=False, ARD=False, X_full=None, alignf=False):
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
    # if K_true is not None:
    #     K_init_full = K_mah(X1=X_full, X2=X_full, M=M_rfm, gamma=gamma, var=1.0)
    #     list_align.append(kernel_alignment(K_true, K_init_full))
    if alignf:
        target_kernel = np.outer(y_train, y_train)
        a_ = np.array([np.trace(target_kernel @ K_init)])
        list_kernels = np.array([K_init])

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

            list_rmse.append(rmse_rfm)

            if alignf:
                a_ = np.append(a_, np.trace(target_kernel @ K_rfm))
                list_kernels = np.append(list_kernels, [K_rfm], axis=0)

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

            if alignf:
                a_ = np.append(a_, np.trace(target_kernel @ K_rfm))
                list_kernels = np.append(list_kernels, [K_rfm], axis=0)

        # from list of kernels compute the M of alignf, which his defined as <K_kc,K_lc>F with k and l in 1..T
        if alignf:
            num_kernels = list_kernels.shape[0]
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
            num_iters = 1000
            patience = 50
            count = 0   
            tol = 1e-6

            # ensure M_alignf is SPD
            M_alignf = project_to_spd(M_alignf, eps=1e-3)
            M_rfm += 1e-12 * np.trace(M_rfm)/d * np.eye(d) # add small jitter to the diagonal to ensure SPD
            M_rfm = 0.5*(M_rfm + M_rfm.T)


            for it in trange(num_iters):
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

        L = np.linalg.cholesky(K_rfm + lam*I_n + 1e-6*I_n) # add small jitter for numerical stability
        w = np.linalg.solve(L, y_train)
        alpha = np.linalg.solve(L.T, w) # shape (n,)
        print(f"Train RMSE: {rmse_rfm:.4f}")
        
    else:
        alpha = alpha_init
        M_rfm = np.eye(d)

    

   
   
    L = np.linalg.cholesky(K_rfm + lam*I_n + 1e-6*I_n) # add small jitter for numerical stability
    w = np.linalg.solve(L, y_train)
    alpha = np.linalg.solve(L.T, w) # shape (n,)
    print(f"Train RMSE: {rmse_rfm:.4f}")

       
    
    
    # print(f"Best Metric Matrix (M):\n{M_rfm}")

    return M_rfm, alpha, list_align, list_rmse, gamma
