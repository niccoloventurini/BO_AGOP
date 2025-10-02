import numpy as np

def kernel_alignment(K1, K2):
    """Compute the alignment between two kernel matrices."""
    inn_prod_K1_k1 = np.sum(K1 * K1)
    inn_prod_K2_k2 = np.sum(K2 * K2)
    inn_prod_K1_k2 = np.sum(K1 * K2)
    alignment = inn_prod_K1_k2 / (np.sqrt(inn_prod_K1_k1) * np.sqrt(inn_prod_K2_k2) + 1e-12)
    return alignment
