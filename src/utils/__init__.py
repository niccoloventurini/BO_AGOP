from .synt_data import create_synthetic_data, K_mah, create_synth_joint, compute_kl_divergence, toy_data, toy_data_neg, colville_neg, low_rank_deterministic, low_rank_deterministic_test
from .kernel_alignment import kernel_alignment, kernel_alignment_yy, kernel_alignment_centered, kernel_alignment_yy_centered
from .GP import MahalanobisLaplaceKernel, ExactGPModel, train_gp, get_gpy_model
from .RFM_class import RFM, project_to_spd
# from ...old.increasing_data_point.synth_data_over_n import train_and_plot_synthetic, train_and_plot_synthetic_ARD  # they were used, now there are new function (in curse of dim), wait before deleting
# from ...old.increasing_data_point.gen_data_over_n import train_and_plot_gen, train_and_plot_gen_ARD # they were used, now there are new function (in curse of dim), wait before deleting
from .data_over_n_seed import train_and_plot_gen_ARD_seed, train_and_plot_synthetic_ARD_seed, train_and_plot_synthetic_seed
from .curse_of_dim import synthetic_over_n, gen_over_n
from .wasserstein_func import compute_bures_wasserstein, gp_posterior_latent, gaussian_wasserstein2, apply_var_scale_to_model, nlpd_and_coverage, cov_shape_metrics
from .k_matern import K_matern
from .scaler import TorchStandardScaler
from .models import GPLaplaceARDFull, GPLaplace
from .models_gp import ExpMahalanobisDistanceKernel, ExpMahalanobisDistanceKernelARDFull
from .GPOracle import GPOracle