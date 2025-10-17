from utils import train_and_plot_synthetic_ARD_seed, train_and_plot_gen_ARD_seed, train_and_plot_synthetic_seed
import numpy as np

# list_n = [10, 20, 50, 100, 200, 500, 1000, 1500, 2000]
N = 2000


list_n = np.concatenate(
        (np.arange(20, int(0.1 * N), 20), np.arange(int(0.1 * N), N + 1, 450))
    )

test_n = 500
T = 10  # number of RFM iterations
T_gp = 1000  # number of GP training iterations
norm_control = False
dim_list = [2,3,4,5]
# dim_list = [4,5]

# list_n = [5, 10, 20, 50]#, 100, 200, 500, 1000, 1500, 2000]
for dim in dim_list:
    print(f" ---- Now training on synthetic data with dim={dim} ---- ")
    
    # # train RFM and GP on synthetic data
    train_and_plot_synthetic_ARD_seed(list_n=list_n, test_n=test_n, T=T, T_gp=T_gp, norm_control=norm_control, dim=dim)

    print(f" ---- Now training on generated data with dim={dim} ---- ")
    # desc = ["cubic", "fstar", "randmat"]
    desc = ["cubic", "fstar"]
    # train RFM and GP on generated data with different functions
    train_and_plot_gen_ARD_seed(list_n=list_n, desc=desc, test_n=test_n, T=T, T_gp=T_gp, norm_control=norm_control, dim=dim)

    # train_and_plot_synthetic_seed(list_n=list_n, test_n=test_n, T=T, T_gp=T_gp, norm_control=norm_control, dim=dim)