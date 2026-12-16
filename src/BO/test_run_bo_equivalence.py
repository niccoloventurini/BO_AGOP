"""
Check that run_bo.py with the default (thesis) options reproduces the original thesis scripts
opti_from_GP_sample_low_rank_3_mod.py and opti_low_rank_deterministic_3_mod.py.

The original script is run on a short configuration (its variables at the top are patched, the figures are written
to a temporary folder), then run_bo.py on the same configuration with the options of the thesis scripts
(--rfm_backend numpy --y_norm thesis --oracle exact, and --ard_no_noise for gp_sample); the queried values y of every model are compared.
Kernel MahalanobisLaplace (default): with LaplaceSquared the GP-ARD baseline differs on purpose (squared distance fixed
on 2026-12-14).

    CUDA_VISIBLE_DEVICES= uv run python src/BO/test_run_bo_equivalence.py --budget 120 --d 10 --seed 0
(budget > 100 so that the standardisation of y is also exercised; ~5-10 min per problem on CPU)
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
import torch

HERE = Path(__file__).resolve().parent
SCRIPTS = {"gp_sample": ("opti_from_GP_sample_low_rank_3_mod.py", "Post_20_it_norm_low_rank_3_models",
                         "BO_data_d{d}_rank_5_{kernel}.pt"),
           "deterministic": ("opti_low_rank_deterministic_3_mod.py",
                             "zz_40_maxit_100_norm_Post_20_it_low_rank_deterministic_3_models",
                             "BO_data_d{d}_lr5_det_{kernel}.pt")}
KEYS = {"GP-ARD": "y_compute_gp", "GP-RFM": "y_compute_rfm", "GP-RFM-ARD-each-it": "y_compute_rfm_ARD_each_it"}


def patch(src, d, seed, budget, kernel):
    src = re.sub(r"^list_seed = .*$", f"list_seed = [{seed}]", src, flags=re.M)
    src = re.sub(r"^list_dim = .*$", f"list_dim = [{d}]", src, flags=re.M)
    src = re.sub(r"^budget = .*$", f"budget = {budget}", src, flags=re.M)
    src = re.sub(r"^bool_Laplacian = .*$", f"bool_Laplacian = {kernel != 'Matern'}", src, flags=re.M)
    src = re.sub(r"^bool_squared = .*$", f"bool_squared = {kernel == 'LaplaceSquared'}", src, flags=re.M)
    src = re.sub(r"^kernel_type = 'LaplaceSquared'\s*$", "", src, flags=re.M)  # hard-coded override (deterministic)
    # numpy >= 2.3 refuses float() of a 1-element array (print only, no effect on the results)
    src = src.replace("float(tmp_max_lr_det))", "float(np.ravel(tmp_max_lr_det)[0]))")
    return src


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--problems", nargs="+", default=["deterministic", "gp_sample"])
    p.add_argument("--kernel", default="MahalanobisLaplace")
    p.add_argument("--d", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--budget", type=int, default=120)
    args = p.parse_args()
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
    ok = True
    for problem in args.problems:
        script, folder, fname = SCRIPTS[problem]
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            src = patch((HERE / script).read_text(), args.d, args.seed, args.budget, args.kernel)
            (tmp / "old.py").write_text(src)
            print(f"[{problem}] original script ...", flush=True)
            subprocess.run([sys.executable, "old.py"], cwd=tmp, env=env, check=True, stdout=subprocess.DEVNULL)
            old = torch.load(tmp / "src" / "BO" / "Data" / folder / fname.format(d=args.d, kernel=args.kernel),
                             weights_only=False)
            print(f"[{problem}] run_bo.py ...", flush=True)
            thesis_opts = ["--rfm_backend", "numpy", "--y_norm", "thesis", "--oracle", "exact",
                           "--ard_kernel", "laplace", "--matern_ls", "one"]  # thesis values (defaults changed 2026-12-16)
            thesis_opts += ["--ard_no_noise"] if problem == "gp_sample" else []
            subprocess.run([sys.executable, str(HERE / "run_bo.py"), "--problems", problem, "--kernel", args.kernel,
                            "--dims", str(args.d), "--seeds", str(args.seed), "--budget", str(args.budget),
                            "--out_dir", str(tmp / "new"), "--log_dir", str(tmp / "logs"), "--print_every", "1000",
                            *thesis_opts], env=env, check=True, stdout=subprocess.DEVNULL)
            new = json.loads(next((tmp / "new").rglob("*.json")).read_text())
            for model, key in KEYS.items():
                y_old = np.asarray(old[key]).reshape(-1)
                y_new = np.asarray(new["results"][model]["y"])
                diff = np.abs(y_old - y_new).max()
                same = diff == 0
                ok &= bool(same)
                first = int(np.argmax(y_old != y_new)) if not same else None
                print(f"[{problem}] {model:16s} max|y_old - y_new| = {diff:.2e}"
                      + ("  identical" if same else f"  first difference at iteration {first}"))
            if problem == "gp_sample":
                r_old = float(np.asarray(old["regret_gp"]).reshape(-1)[0] + np.asarray(old[KEYS['GP-ARD']]).reshape(-1)[0])
                print(f"[{problem}] reference max: old {r_old:.6f}  new {new['reference_max']:.6f}")
    print("ALL IDENTICAL" if ok else "DIFFERENCES FOUND")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()