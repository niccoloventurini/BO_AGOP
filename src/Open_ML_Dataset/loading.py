# from sklearn.datasets import fetch_openml
import openml
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import numpy as np
import torch


dataset_idx = 4
type_ids = {
    44132,  # 0 cpu-act
    44133,  # 1 pol
    44134,  # 2 elevators
    44135,  # 3 isolet
    44136,  # 4 wine-quality
    44137,  # 5 Ailerons
    44138,  # 6 houses
    44139,  # 7 house-16H
    44141,  # 8 Brazilian-houses
    44142,  # 9 Bike-Sharing-Demand
    44144,  # 10 house-sales
    44145,  # 11 sulfur
    44147,  # 12 MiamiHousing2016
    44148,  # 13 superconduct
    44025,  # 14 california
    44026,  # 15 fifa
}
dataset_id = list(type_ids)[dataset_idx]
dataset = openml.datasets.get_dataset(dataset_id)
# dataset_name = dataset.name
X, y, _, _ = dataset.get_data(dataset_format='dataframe', target=dataset.default_target_attribute)
X, y = X.values, y.values.astype(np.float64)

# split the data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")
# to torch and device
dtype  = torch.float32
X_train = torch.tensor(X_train, dtype=dtype, device=device)
y_train = torch.tensor(y_train, dtype=dtype, device=device)
X_test = torch.tensor(X_test, dtype=dtype, device=device)
y_test = torch.tensor(y_test, dtype=dtype, device=device)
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

Xscaler = TorchStandardScaler()
yscaler = TorchStandardScaler()

X_train = Xscaler.fit_transform(X_train)
X_test = Xscaler.transform(X_test)

y_train = yscaler.fit_transform(y_train)
y_test = yscaler.transform(y_test)

print(f"Train set size: {X_train.shape[0]} samples, {X_train.shape[1]} features")

from utils import train_gp, RFM, get_gpy_model
model_gp, likelihood_gp, K_gp, list_loss_gp, M_gp, gamma_gp, list_rmse_train_gp, _, _, _, _ = train_gp(
                T=250, X_train=X_train, y_train=y_train, X_test=None, y_test=None, full_metric=False,K_true=None, M_true=None
            )
X_train_np = X_train.cpu().numpy()
y_train_np = y_train.cpu().numpy()

rfm_model_ARD = RFM(
                X_train=X_train_np, y_train=y_train_np.flatten(), T=3, norm_control=False, gamma=1.0, eps=1e-3, lam=1e-3, K_true=None, baseline=False, ARD=True, alignf=False, y_train_full=None, each_iter=False, M_true=None
            )

rfm_model_ARD.fit()

gp_rfm_ARD, likelihood_rfm_ARD = get_gpy_model(
            Xtr=X_train, ytr=y_train.flatten(), gamma_=rfm_model_ARD.gamma, var_=1.0, no_noise=False, M_=rfm_model_ARD.M_rfm, kernel_type='MahalanobisLaplace'
        )
