import numpy as np

def kernel_alignment(K1, K2):
    """Compute the alignment between two kernel matrices."""
    K1 = remove_diag(K1); K2 = remove_diag(K2) # to avoid bias from diagonal elements
    inn_prod_K1_k1 = np.sum(K1 * K1)
    inn_prod_K2_k2 = np.sum(K2 * K2)
    inn_prod_K1_k2 = np.sum(K1 * K2)
    alignment = inn_prod_K1_k2 / (np.sqrt(inn_prod_K1_k1) * np.sqrt(inn_prod_K2_k2) + 1e-12)
    return alignment

def remove_diag(A): 
    B = A.copy(); np.fill_diagonal(B, 0.0); return B


def kernel_alignment_yy(K1, y):
    """Compute the alignment between a kernel matrix and the y vector."""

    K1_nd = remove_diag(K1); yy_nd = remove_diag(np.outer(y, y))
    inn_prod_K1_yy = np.sum(K1_nd * yy_nd)
    inn_prod_yy_yy = np.sum(yy_nd * yy_nd)
    inn_prod_K1_K1 = np.sum(K1_nd * K1_nd)
    alignment = inn_prod_K1_yy / (np.sqrt(inn_prod_yy_yy) * np.sqrt(inn_prod_K1_K1) + 1e-12)
    return alignment

def kernel_alignment_yy_centered(K1, y):
    """Compute the alignment between a centered kernel matrix and the y vector."""
    n = K1.shape[0]
    ones = np.ones((n,1))
    H = np.eye(n) - (ones @ ones.T)/n
    K1c = H @ K1 @ H
    y = y - np.mean(y)
    yy = np.outer(y, y)
    inn_prod_K1c_yy = np.sum(K1c * yy)
    inn_prod_yy_yy = np.sum(yy * yy)
    inn_prod_K1c_K1c = np.sum(K1c * K1c)
    alignment = inn_prod_K1c_yy / (np.sqrt(inn_prod_yy_yy) * np.sqrt(inn_prod_K1c_K1c) + 1e-12)
    return alignment 

def kernel_alignment_centered(K1, K2):
    """Compute the centered alignment between two kernel matrices."""
    n = K1.shape[0]
    ones = np.ones((n,1))
    H = np.eye(n) - (ones @ ones.T)/n
    K1c = H @ K1 @ H
    K2c = H @ K2 @ H

    inn_prod_K1c_K1c = np.sum(K1c * K1c)
    inn_prod_K2c_K2c = np.sum(K2c * K2c)
    inn_prod_K1c_K2c = np.sum(K1c * K2c)
    alignment = inn_prod_K1c_K2c / (np.sqrt(inn_prod_K1c_K1c) * np.sqrt(inn_prod_K2c_K2c) + 1e-12)
    
    return alignment