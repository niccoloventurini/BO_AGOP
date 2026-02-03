import torch

class TorchStandardScaler:
    """
    Standard scaler for torch tensors.
    Standardizes features by removing the mean and scaling to unit variance.
    
    Parameters
    ----------
    unbiased : bool, default=False
        If True, uses unbiased estimator for standard deviation (N-1 in denominator).
    eps : float, default=1e-8
        Small value to avoid division by zero in scaling.
    """
    def __init__(self, unbiased=False, eps=1e-8):
        self.mean_ = None
        self.std_ = None
        self.unbiased = unbiased
        self.eps = eps
    def fit(self, X):
        self.mean_ = X.mean(dim=0)
        self.std_ = X.std(dim=0, unbiased=self.unbiased)
        self.std_ = torch.clamp(self.std_, min=self.eps)
    def transform(self, X):
        return (X - self.mean_) / self.std_
    def fit_transform(self, X):
        self.fit(X)
        return self.transform(X)
    def inverse_transform(self, X):
        return X * self.std_ + self.mean_
    def inverse_transform_std(self, X):
        return X * self.std_