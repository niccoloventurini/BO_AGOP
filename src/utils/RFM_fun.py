import numpy as np
from utils import K_mah
from scipy.spatial.distance import cdist
from utils.kernel_alignment import kernel_alignment


def norm_trace(M): return M * (M.shape[0]/np.trace(M)) # normalize M to have trace = d

def eig_ratio_angle(M):
    w,V = np.linalg.eigh(M) # eigenvalues and eigenvectors of M
    v1 = V[:, -1] # eigenvector of largest eigenvalue
    return (w[-1]/max(w[0],1e-12),
            (np.degrees(np.arctan2(v1[1],v1[0])) % 180)) # ratio of largest to smallest eigenvalue, angle of largest eigenvector



def rsvd_norm_control(J, keep_p=0.5):
    """
    Perform rank-k approximation of J using randomized SVD, keeping the top keep_p proportion of singular values.
    """
    k = int(keep_p * J.shape[1])
    u, s, v = np.linalg.svd(J, full_matrices=False)
    return np.dot(u[:, :k], np.dot(np.diag(s[:k]), v[:k, :]))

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

def rfm(T, X, y_true, K_true=None, gamma=1.0, eps=1e-12, lam=1e-3, X_test=None, y_test=None):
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
    n = X.shape[0]
    d = X.shape[1]
    m = y_true.shape[1] if len(y_true.shape) > 1 else 1
    M_rfm = np.eye(d) # initial M as identity matrix of size dxd


    list_align = []
    list_rmse = []
    list_rmse_test = []
    best_M = M_rfm
    best_rmse = float("inf")

    # add the initial RMSE with initial M (identity matrix)
    K_init = K_mah(X1=X, X2=X, M=M_rfm, gamma=gamma, var=1.0)
    # y_init = np.linalg.solve(K_init + lam*np.eye(n), y_true)
    L_init = np.linalg.cholesky(K_init + lam*np.eye(n) + 1e-6*np.eye(n)) # add small jitter for numerical stability
    w_init = np.linalg.solve(L_init, y_true)
    alpha_init = np.linalg.solve(L_init.T, w_init) # shape (n,)
    y_init = alpha_init @ K_init
    rmse_init = np.sqrt(np.mean((y_true - y_init)**2))
    list_rmse.append(rmse_init)
    if K_true is not None:
        list_align.append(kernel_alignment(K_true, K_init))

    if X_test is not None and y_test is not None:
        K_tetr = K_mah(X1=X_test, X2=X, M=M_rfm, gamma=gamma, var=1.0)
        y_rfm_test = alpha_init @ K_tetr.T
        rmse_rfm_test = np.sqrt(np.mean((y_test - y_rfm_test)**2))
        list_rmse_test.append(rmse_rfm_test)
        best_rmse = rmse_rfm_test

    for t in range(T):
        K_m = K_mah(X1=X, X2=X, M=M_rfm, gamma=gamma, var=1.0)

        # Compute alpha
        L = np.linalg.cholesky(K_m + lam*np.eye(n) + 1e-6*np.eye(n)) # add small jitter for numerical stability
        w = np.linalg.solve(L, y_true)
        alpha = np.linalg.solve(L.T, w) # alpha = (K_m + lam*I)^-1 * y_true, shape (n,)

        

        # Compute gradient and update M
        M_rfm  = gradient_wrt_X_kern(X, alpha, M_rfm, gamma=gamma, eps=eps) 

        K_rfm = K_mah(X1=X, X2=X, M=M_rfm, gamma=gamma, var=1.0)
        y_rfm = alpha @ K_rfm
        rmse_rfm = np.sqrt(np.mean((y_true - y_rfm)**2))

        if X_test is not None and y_test is not None:
            K_tetr = K_mah(X1=X_test, X2=X, M=M_rfm, gamma=gamma, var=1.0)
            y_rfm_test = alpha @ K_tetr.T
            rmse_rfm_test = np.sqrt(np.mean((y_test - y_rfm_test)**2))
            list_rmse_test.append(rmse_rfm_test)

            if rmse_rfm_test < best_rmse:
                best_rmse = rmse_rfm_test
                best_M = M_rfm

        if K_true is not None:
            list_align.append(kernel_alignment(K_true, K_m))
        list_rmse.append(rmse_rfm)

    print(f"Best Test RMSE: {best_rmse:.4f}")
    print(f"Best Metric Matrix (M):\n{best_M}")
    # K_m = K_mah(X1=X, M=M_rfm, gamma=gamma, var=1.0)
    # y_rfm = alpha @ K_m
    # rmse_rfm = np.sqrt(np.mean((y_true - y_rfm)**2))
    # list_rmse.append(rmse_rfm)
    # list_align.append(kernel_alignment(K_true, K_m))
    # if X_test is not None and y_test is not None:
    #     K_tetr = K_mah(X_test, X, M_rfm, gamma=gamma, var=1.0)
    #     y_rfm_test = alpha @ K_tetr.T
    #     rmse_rfm_test = np.sqrt(np.mean((y_test - y_rfm_test)**2))
    #     list_rmse_test.append(rmse_rfm_test)

    return M_rfm, alpha, list_align, list_rmse, list_rmse_test
