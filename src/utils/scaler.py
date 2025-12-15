class TorchStandardScaler:
    def __init__(self):
        self.mean_ = None
        self.std_ = None
    def fit(self, X):
        self.mean_ = X.mean(dim=0)
        self.std_ = X.std(dim=0)
    def transform(self, X):
        return (X - self.mean_) / self.std_
    def fit_transform(self, X):
        self.fit(X)
        return self.transform(X)
    def inverse_transform(self, X):
        return X * self.std_ + self.mean_
    def inverse_transform_std(self, X):
        return X * self.std_