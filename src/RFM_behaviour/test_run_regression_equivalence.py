"""
Check that run_regression.py with the thesis options reproduces the thesis regression scripts
NLL_preproc_low_rank_3_models.py (gp_sample) and NLL_preproc_low_rank_deterministic_3_models.py (deterministic),
both run with the current src/utils.

The original script is run on a short configuration (its variables at the top are patched, the Windows output paths
are replaced by a temporary folder, the input() prompts disabled), then run_regression.py on the same configuration with
--data thesis --x_norm standardize --eval thesis --rfm_backend numpy --ard_kernel laplace --matern_ls one
--max_cholesky_size 800; every array of the npz of the thesis script (test RMSE, test and train NLL of the three models,
RMSE of the true posterior mean for gp_sample) is compared with the JSON, bit for bit.
Keep n <= 800: above, GPyTorch uses randomised CG/Lanczos and the result depends on the order of the calls.
Runs on CPU (CUDA_VISIBLE_DEVICES= is set for both).

    uv run python src/RFM_behaviour/test_run_regression_equivalence.py                       # 3 kernels x 2 problems
    uv run python src/RFM_behaviour/test_run_regression_equivalence.py --kernels Matern --d 15 --n_list 20,300
"""

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SCRIPTS = {"gp_sample": "NLL_preproc_low_rank_3_models.py",
           "deterministic": "NLL_preproc_low_rank_deterministic_3_models.py"}
# npz key -> (model, metric) in the JSON; the deterministic script writes ARD_each_it with capitals
KEYS = {"rmse_test_{m}_np": "rmse", "nll_{m}_np": "nll", "nll_train_{m}_np": "nll_train"}
MODEL_KEYS = {"GP-ARD": "gp", "GP-RFM": "rfm", "GP-RFM-ARD-each-it": "rfm_ard_each_it"}


def patch(src, d, seed, n_list, kernel):
    src = re.sub(r"^list_seed = .*$", f"list_seed = [{seed}]", src, flags=re.M)
    src = re.sub(r"^list_dim = .*$", f"list_dim = [{d}]", src, flags=re.M)
    src = re.sub(r"^list_n = .*$", f"list_n = {n_list}", src, flags=re.M)
    src = re.sub(r"^bool_Laplacian = .*$", f"bool_Laplacian = {kernel != 'Matern'}", src, flags=re.M)
    src = re.sub(r"^bool_squared = .*$", f"bool_squared = {kernel == 'LaplaceSquared'}", src, flags=re.M)
    # Windows output paths -> ./out (the folder exists: no makedirs, no input() prompt)
    src = re.sub(r"os\.path\.exists\(fr'[^']*'\)", "True", src)
    src = src.replace("input(", "print(")
    src = re.sub(r"np\.savez\(fr'[^']*'", "np.savez(f'out/NLL_data_d{dim}.npz'", src)
    src = re.sub(r"plt\.savefig\(fr'[^']*'\)", "plt.savefig('out/fig.png')", src)
    return src


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--problems", nargs="+", default=["deterministic", "gp_sample"])
    p.add_argument("--kernels", nargs="+", default=["MahalanobisLaplace", "LaplaceSquared", "Matern"])
    p.add_argument("--d", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n_list", default="20,50,150")
    args = p.parse_args()
    n_list = [int(v) for v in args.n_list.split(",")]
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
    thesis_opts = ["--data", "thesis", "--x_norm", "standardize", "--eval", "thesis", "--rfm_backend", "numpy",
                   "--ard_kernel", "laplace", "--matern_ls", "one", "--max_cholesky_size", "800"]
    ok = True
    for problem in args.problems:
        for kernel in args.kernels:
            with tempfile.TemporaryDirectory() as tmp:
                tmp = Path(tmp)
                (tmp / "out").mkdir()
                (tmp / "old.py").write_text(patch((HERE / SCRIPTS[problem]).read_text(), args.d, args.seed, n_list,
                                                  kernel))
                print(f"[{problem} {kernel}] thesis script ...", flush=True)
                subprocess.run([sys.executable, "-W", "ignore::SyntaxWarning", "old.py"], cwd=tmp, env=env, check=True, stdout=subprocess.DEVNULL)
                old = dict(np.load(tmp / "out" / f"NLL_data_d{args.d}.npz"))
                print(f"[{problem} {kernel}] run_regression.py ...", flush=True)
                subprocess.run([sys.executable, str(HERE / "run_regression.py"), "--problems", problem, "--kernel",
                                kernel, "--dims", str(args.d), "--seeds", str(args.seed), "--n_list", args.n_list,
                                "--out_dir", str(tmp / "new"), "--log_dir", str(tmp / "logs"), *thesis_opts],
                               env=env, check=True, stdout=subprocess.DEVNULL)
                new = json.loads(next((tmp / "new").rglob("*.json")).read_text())
                worst = 0.0
                for model, mk in MODEL_KEYS.items():
                    for key, metric in KEYS.items():
                        k = key.format(m=mk)
                        if k not in old:
                            k = key.format(m=mk.replace("ard_each_it", "ARD_each_it"))
                        a = np.asarray(old[k]).reshape(-1)
                        b = np.array([new["results"][str(n)][model][metric] for n in n_list])
                        diff = float(np.max(np.abs(a - b)))
                        worst = max(worst, diff)
                        if diff != 0:
                            print(f"   {model:19s} {metric:9s} max|old - new| = {diff:.2e}  old {a}  new {b}")
                if problem == "gp_sample":
                    a = np.asarray(old["rmse_test_realK_allseeds"]).reshape(-1)
                    b = np.array([new["rmse_true_posterior"][str(n)] for n in n_list])
                    worst = max(worst, float(np.max(np.abs(a - b))))
                same = worst == 0.0
                ok &= same
                print(f"[{problem} {kernel}] " + ("identical" if same else f"DIFFERENT (max {worst:.2e})"), flush=True)
    print("ALL IDENTICAL" if ok else "DIFFERENCES FOUND")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
