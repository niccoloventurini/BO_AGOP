from utils import  synthetic_over_n, gen_over_n
import numpy as np

N = 2000
list_n = np.concatenate(
        (np.arange(20, int(0.1 * N), 20), np.arange(int(0.1 * N), N + 1, 450))
    )

test_n = 500
T = 10  # number of RFM iterations
T_gp = 1000  # number of GP training iterations
norm_control = False
# dim_list = [2,3,4,5]
dim_list = [10]

for dim in dim_list:
    print(f" ---- Now training on synthetic data with dim={dim} ---- ")

    synthetic_over_n(list_n=list_n, test_n=test_n, T=T, T_gp=T_gp, norm_control=norm_control, dim=dim)

    print(f" ---- Now training on generated data with dim={dim} ---- ")
    
    desc = ["cubic", "fstar", "randmat"]
    gen_over_n(list_n=list_n, desc=desc, test_n=test_n, T=T, T_gp=T_gp, norm_control=norm_control, dim=dim)
