from utils import create_synthetic_data
import numpy as np
import os

data_n = 50

# Generate synthetic data
# 1 d axis aligned
X_1_aligned, y_1_aligned, K_1_aligned, ls_1_aligned, M_1_aligned = create_synthetic_data(n=data_n, d=1, rotate=False)
# 1 d rotated
X_1_rotated, y_1_rotated, K_1_rotated, ls_1_rotated, M_1_rotated = create_synthetic_data(n=data_n, d=1, rotate=True)
# 2 d axis aligned
X_2_aligned, y_2_aligned, K_2_aligned, ls_2_aligned, M_2_aligned = create_synthetic_data(n=data_n, d=2, rotate=False)
# 2 d rotated
X_2_rotated, y_2_rotated, K_2_rotated, ls_2_rotated, M_2_rotated = create_synthetic_data(n=data_n, d=2, rotate=True)
# 3 d axis aligned
X_3_aligned, y_3_aligned, K_3_aligned, ls_3_aligned, M_3_aligned = create_synthetic_data(n=data_n, d=3, rotate=False)
# 3 d rotated
X_3_rotated, y_3_rotated, K_3_rotated, ls_3_rotated, M_3_rotated = create_synthetic_data(n=data_n, d=3, rotate=True)

# Save datasets
# create folder inside data
if not os.path.exists('src/Data/Synthetic_data/1d_aligned'):
    os.makedirs('src/Data/Synthetic_data/1d_aligned')
if not os.path.exists('src/Data/Synthetic_data/1d_rotated'):
    os.makedirs('src/Data/Synthetic_data/1d_rotated')
if not os.path.exists('src/Data/Synthetic_data/2d_aligned'):
    os.makedirs('src/Data/Synthetic_data/2d_aligned')
if not os.path.exists('src/Data/Synthetic_data/2d_rotated'):
    os.makedirs('src/Data/Synthetic_data/2d_rotated')
if not os.path.exists('src/Data/Synthetic_data/3d_aligned'):
    os.makedirs('src/Data/Synthetic_data/3d_aligned')
if not os.path.exists('src/Data/Synthetic_data/3d_rotated'):
    os.makedirs('src/Data/Synthetic_data/3d_rotated')

np.savez('src/Data/Synthetic_data/1d_aligned/data_1_aligned.npz', X=X_1_aligned, y=y_1_aligned, K=K_1_aligned, ls=ls_1_aligned, M=M_1_aligned)
np.savez('src/Data/Synthetic_data/1d_rotated/data_1_rotated.npz', X=X_1_rotated, y=y_1_rotated, K=K_1_rotated, ls=ls_1_rotated, M=M_1_rotated)
np.savez('src/Data/Synthetic_data/2d_aligned/data_2_aligned.npz', X=X_2_aligned, y=y_2_aligned, K=K_2_aligned, ls=ls_2_aligned, M=M_2_aligned)
np.savez('src/Data/Synthetic_data/2d_rotated/data_2_rotated.npz', X=X_2_rotated, y=y_2_rotated, K=K_2_rotated, ls=ls_2_rotated, M=M_2_rotated)
np.savez('src/Data/Synthetic_data/3d_aligned/data_3_aligned.npz', X=X_3_aligned, y=y_3_aligned, K=K_3_aligned, ls=ls_3_aligned, M=M_3_aligned)
np.savez('src/Data/Synthetic_data/3d_rotated/data_3_rotated.npz', X=X_3_rotated, y=y_3_rotated, K=K_3_rotated, ls=ls_3_rotated, M=M_3_rotated)