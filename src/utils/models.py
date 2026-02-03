from typing import Tuple, List, Optional, Dict
# import ipdb
from gpytorch.constraints import GreaterThan
import numpy as np
import torch
from torch import Tensor
from torch import nn
from tqdm import tqdm, trange
# from catboost import CatBoostRegressor
from gpytorch.likelihoods import GaussianLikelihood
from .models_gp import GPARDModel, GPLaplaceMahalanobisModel, GPMahalanobisARDFullModel, GPDeepKLModel, train_gp, predict_gp
# from ngboost import NGBRegressor
# from utils import Preprocessing
# from recursive_feature_machine import LaplaceRFM
from sklearn.preprocessing import StandardScaler

"""
Funcitons of Daniel Gedon et al. “Uncertainty Estimation with Recursive Feature Machines”. en. In: June
2024. url: https://openreview.net/forum?id=TBKLXswKnO  to test and compare with
"""

class Preprocessing:
    def __init__(
            self,
            config: dict,
            device: torch.device = torch.device('cpu'),
    ):
        """
        by default the data is in the forward pass converted to a torch tensor
        and in the backward pass also converted to a torch tensor
        """
        self.config = config
        self.standardize = config['standardize']
        self.to_numpy = config['to_numpy']
        self.device = device
        self.X_scaler = StandardScaler()
        self.y_scaler = StandardScaler()

    def fit(self, X: np.ndarray, y: np.ndarray):
        self.X_scaler.fit(X)
        self.y_scaler.fit(y.reshape(-1, 1))

    def transform(self, X: np.ndarray, y: np.ndarray):
        X = self.X_scaler.transform(X)
        y = self.y_scaler.transform(y.reshape(-1, 1)).reshape(-1)
        return X, y

    def inverse_transform(self, y: np.ndarray):
        y = y * self.y_scaler.scale_.item() + self.y_scaler.mean_.item()
        return y

    def preprocess(
            self,
            X_train: np.ndarray,
            y_train: np.ndarray,
            X_test: np.ndarray,
            y_test: np.ndarray
    ):
        if self.standardize:
            # if data is torch tensor
            flag = 0
            if type(X_train) == torch.Tensor:
                flag = 1
                device = X_train.device
                # convert to numpy first
                X_train, y_train = X_train.cpu().numpy(), y_train.cpu().numpy()
                X_test, y_test = X_test.cpu().numpy(), y_test.cpu().numpy()
            self.fit(X_train, y_train)
            X_train, y_train = self.transform(X_train, y_train)
            X_test, y_test = self.transform(X_test, y_test)
            if flag == 1:
                # convert back to torch tensor
                X_train = torch.tensor(X_train, dtype=torch.float32, device=device)
                y_train = torch.tensor(y_train, dtype=torch.float32, device=device)
                X_test = torch.tensor(X_test, dtype=torch.float32, device=device)
                y_test = torch.tensor(y_test, dtype=torch.float32, device=device)

        if not self.to_numpy:
            # check if already torch tensor
            if type(X_train) != torch.Tensor:
                X_train = torch.tensor(X_train, dtype=torch.float32, device=self.device)
                y_train = torch.tensor(y_train, dtype=torch.float32, device=self.device)
                X_test = torch.tensor(X_test, dtype=torch.float32, device=self.device)
                y_test = torch.tensor(y_test, dtype=torch.float32, device=self.device)
            else:
                X_train = X_train.to(self.device)
                y_train = y_train.to(self.device)
                X_test = X_test.to(self.device)
                y_test = y_test.to(self.device)
        return X_train, y_train, X_test, y_test

    def postprocess(
            self,
            y_mean,
            y_std,
            y_test,
            y_train,
    ):
        if self.to_numpy:
            y_mean = torch.tensor(y_mean, dtype=torch.float32, device=self.device)
            y_std = torch.tensor(y_std, dtype=torch.float32, device=self.device)
            # if y_test is not tensor
            if type(y_test) != torch.Tensor:
                y_test = torch.tensor(y_test, dtype=torch.float32, device=self.device)
            else:
                y_test = y_test.to(self.device)
            if type(y_train) != torch.Tensor:
                y_train = torch.tensor(y_train, dtype=torch.float32, device=self.device)
            else:
                y_train = y_train.to(self.device)
        if self.standardize:
            y_mean = self.inverse_transform(y_mean)
            y_std = self.y_scaler.scale_.item() * y_std
            y_test = self.inverse_transform(y_test)
            y_train = self.inverse_transform(y_train)
        return y_mean, y_std, y_test, y_train
    


class ModelGeneric(nn.Module):
    def __init__(self,
                 data_train: Tuple[Tensor, Tensor],
                 data_test: Tuple[Tensor, Tensor],
                 config: Dict,
                 device: torch.device = torch.device("cpu"),
                 verbose: Optional[bool] = False,
                 ):
        super(ModelGeneric, self).__init__()
        self.config = config
        self.device = device
        self.verbose = verbose

        # define preprocessing
        self.preprocessing = Preprocessing(config, device)
        X_train, y_train, X_test, y_test = self.preprocessing.preprocess(*data_train, *data_test)
        self.X_train = X_train
        self.y_train = y_train
        self.X_test = X_test
        self.y_test = y_test

        self.likelihood = None
        self.model = None
        self.weight_matrix = None
        self.def_model()

    def def_model(self):
        raise NotImplementedError

    def preprocessed_data(self):
        return self.X_train, self.y_train, self.X_test, self.y_test

    def postprocess_data(self, y_mean: Tensor, y_std: Tensor,
                         y_test: Tensor, y_train: Tensor) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
        return self.preprocessing.postprocess(y_mean, y_std, y_test, y_train)

    def fit(self, X: Tensor, y: Tensor, desc: str = "Training") -> None:
        raise NotImplementedError

    def predict(self, X: Tensor) -> Tuple[Tensor, Tensor]:
        raise NotImplementedError


class GPGeneric(ModelGeneric):
    def __init__(self,
                 data_train: Tuple[Tensor, Tensor],
                 data_test: Tuple[Tensor, Tensor],
                 config: Dict,
                 device: torch.device = torch.device("cpu"),
                 verbose: Optional[bool] = False,
                 ):
        super(GPGeneric, self).__init__(data_train, data_test, config, device, verbose)

    def def_model(self):
        # define GP
        self.likelihood = GaussianLikelihood().to(self.device)
        self.model = GPARDModel(
            self.X_train, self.y_train,
            self.likelihood,
            ard_num_dims=self.config["ard_num_dims"]
        ).to(self.device)

        # self.likelihood = GaussianLikelihood(
        #     noise_constraint=GreaterThan(1e-3)
        # ).to(self.device)


    def fit(self, X: Tensor, y: Tensor, desc: str = "Training") -> None:
        self.model, self.likelihood = train_gp(
            X, y,
            self.model, self.likelihood,
            num_iter=self.config["n_iter"],
            lr=self.config["lr"],
            desc=desc,
            verbose=self.verbose,
        )

    def predict(self, X: Tensor) -> Tuple[Tensor, Tensor]:
        y_mean, y_std = predict_gp(X, self.model, self.likelihood)
        return y_mean, y_std


class GPRBF(GPGeneric):
    def __init__(self,
                 data_train: Tuple[Tensor, Tensor],
                 data_test: Tuple[Tensor, Tensor],
                 config: Dict,
                 device: torch.device = torch.device("cpu"),
                 verbose: Optional[bool] = False,
                 ):
        super(GPRBF, self).__init__(data_train, data_test, config, device, verbose)

    def def_model(self):
        # define GP
        self.likelihood = GaussianLikelihood().to(self.device)
        self.model = GPARDModel(
            self.X_train, self.y_train,
            self.likelihood,
            ard_num_dims=self.config["ard_num_dims"]
        ).to(self.device)


class GPLaplace(GPGeneric):
    def __init__(self,
                 data_train: Tuple[Tensor, Tensor],
                 data_test: Tuple[Tensor, Tensor],
                 config: Dict,
                 device: torch.device = torch.device("cpu"),
                 verbose: Optional[bool] = False,
                 ):
        super(GPLaplace, self).__init__(data_train, data_test, config, device, verbose)

    def def_model(self):
        # define GP
        self.likelihood = GaussianLikelihood().to(self.device)
        self.model = GPLaplaceMahalanobisModel(
            self.X_train, self.y_train,
            self.likelihood,
            ard_num_dims=self.config["ard_num_dims"]
        ).to(self.device)


class GPLaplaceARDFull(GPGeneric):
    def __init__(self,
                 data_train: Tuple[Tensor, Tensor],
                 data_test: Tuple[Tensor, Tensor],
                 config: Dict,
                 device: torch.device = torch.device("cpu"),
                 verbose: Optional[bool] = False,
                 ):
        super(GPLaplaceARDFull, self).__init__(data_train, data_test, config, device, verbose)

    def def_model(self):
        # define GP
        self.likelihood = GaussianLikelihood().to(self.device)
        self.model = GPMahalanobisARDFullModel(
            self.X_train, self.y_train,
            self.likelihood,
            # ard_num_dims=self.config["ard_num_dims"],
            ard_num_dims=1,
            squared=False,
        ).to(self.device)

