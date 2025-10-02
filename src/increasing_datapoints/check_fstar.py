import numpy as np
import matplotlib.pyplot as plt

data_fstar = np.load("src/Fig/curse_of_dimensionality/d_25/RMSE/data_fstar.npy")

print(data_fstar)

N = 2000
# list_n = np.concatenate(
#         (np.arange(10, int(0.1 * N), 5), np.arange(int(0.1 * N), N + 1, 100))
#     )

list_n = np.concatenate(
        (np.arange(20, int(0.1 * N), 20), np.arange(int(0.1 * N), N + 1, 450))
    )


plt.figure(figsize=(12, 7))
plt.plot(list_n, data_fstar[0], label="RFM Baseline", marker='o')
plt.plot(list_n, data_fstar[1], label="RFM", marker='o')
plt.plot(list_n, data_fstar[2], label="GP Diag Metric", marker='x')
plt.plot(list_n, data_fstar[3], label="GP Full Metric", marker='x')
plt.xlabel("Number of training points (n)", fontsize=14, fontweight='bold')
plt.ylabel("RMSE", fontsize=14, fontweight='bold')
plt.yscale("log")
# plt.ylim(bottom=1e-1, top=2*1e1)
plt.legend()
plt.title(f"RMSE over n for fstar", fontsize=16, fontweight='bold')
plt.grid()  
plt.savefig(f"check_fstar.png", dpi=300, bbox_inches="tight")