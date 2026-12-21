#!/usr/bin/env bash
# Launch the regression grid in a tmux session: one window per (problem, kernel), each window runs d in DIMS
# (default 5,10,15, as the BO) x seeds SEEDS (default 0-4) x all n sequentially, THREADS threads per window.
# DEVICE=cpu (default, CUDA_VISIBLE_DEVICES= so nothing goes to the GPU) or DEVICE=cuda (all windows share the GPU).
# All arguments are passed to run_regression.py.
#
#   bash src/RFM_behaviour/run_regression_grid.sh --data nested --x_norm none --tag r_mle500 <model options>
#   THREADS=4 KERNELS="MahalanobisLaplace" PROBLEMS=deterministic bash src/RFM_behaviour/run_regression_grid.sh ...
#   N_LIST=50,300,1000 SEEDS=0-1 DIMS=10,15 bash src/RFM_behaviour/run_regression_grid.sh ...   # pilot
#
# Interrupted runs: launch the same command again (n already done are skipped).
# Follow: tmux attach -t <session printed at start>   (Ctrl-b n / p: next / previous window, Ctrl-b d: detach)
# Wait for the end (e.g. to chain two grids): uv run python src/RFM_behaviour/status_regression.py --wait
set -euo pipefail
EXTRA="$*"
THREADS=${THREADS:-2}
DEVICE=${DEVICE:-cpu}
DIMS=${DIMS:-5,10,15}
SEEDS=${SEEDS:-0-4}
N_LIST=${N_LIST:-20,30,40,50,75,100,125,150,200,250,300,500,700,900,1000,1500}
PROBLEMS=${PROBLEMS:-"gp_sample deterministic"}
KERNELS=${KERNELS:-"MahalanobisLaplace LaplaceSquared Matern"}
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
SESSION=${SESSION:-reg_$(date +%m%d_%H%M)}

tmux has-session -t "$SESSION" 2>/dev/null && { echo "tmux session $SESSION already exists"; exit 1; }
tmux new-session -d -s "$SESSION" -n info "echo session $SESSION: DEVICE=$DEVICE run_regression.py $EXTRA; bash"
for problem in $PROBLEMS; do
  for kernel in $KERNELS; do
    if [[ "$DEVICE" == "cpu" ]]; then envs="CUDA_VISIBLE_DEVICES="; else envs="PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True"; fi
    cmd="cd $ROOT && $envs uv run python src/RFM_behaviour/run_regression.py --problems $problem --kernel $kernel \
--dims $DIMS --seeds $SEEDS --n_list $N_LIST --threads $THREADS --device $DEVICE $EXTRA; echo DONE; bash"
    tmux new-window -t "$SESSION" -n "${problem:0:3}_${kernel:0:7}" "$cmd"
  done
done
echo "started tmux session $SESSION ($(tmux list-windows -t "$SESSION" | wc -l) windows). Attach: tmux attach -t $SESSION"
