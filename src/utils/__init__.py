from .synt_data import create_synthetic_data, K_mah, create_synth_joint
from .kernel_alignment import kernel_alignment, kernel_alignment_yy, kernel_alignment_centered, kernel_alignment_yy_centered
from .GP import MahalanobisLaplaceKernel, ExactGPModel, train_gp
from .RFM_class import RFM
# from ...old.increasing_data_point.synth_data_over_n import train_and_plot_synthetic, train_and_plot_synthetic_ARD  # they were used, now there are new function (in curse of dim), wait before deleting
# from ...old.increasing_data_point.gen_data_over_n import train_and_plot_gen, train_and_plot_gen_ARD # they were used, now there are new function (in curse of dim), wait before deleting
from .data_over_n_seed import train_and_plot_gen_ARD_seed, train_and_plot_synthetic_ARD_seed, train_and_plot_synthetic_seed
from .curse_of_dim import synthetic_over_n, gen_over_n